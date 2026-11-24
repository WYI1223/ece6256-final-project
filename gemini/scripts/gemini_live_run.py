#!/usr/bin/env python3
"""Gemini Live over our synthetic test set (design/task_pool.md A1): stream the user channel of each clip to a Live session
at real-time pace and record what comes back, so Gemini's proactive audio can be read on the same near-field cells as Moshi.

Key: GEMINI_API_KEY from the environment, else from --env_file (KEY=VALUE lines; default <repo>/.env, git-ignored). The key
is never printed. Dependencies: google-genai, numpy, soundfile, scipy (gemini/requirements.txt). No GPU.

Data: an extracted fdb_test_v0 (the archive data_synth_fdb_test_v0.tar, no longer in the local archive since 2026-11-23, unpacks to
data/synth/fdb_test_v0/<arm>/<n>/{input.wav, metadata.json, ...}); the user channel is input.wav, mono, resampled here
to 16 kHz 16-bit PCM. metadata.json "timestamps" = [t0, t1] of the overlap event.

Per clip (one Live session each, audio-only sessions are limited to 15 min, ours are 20-40 s):
  the chunks are sent at real-time pace (--chunk_ms), then --tail_s of silence so a late answer can still arrive, then
  audio_stream_end and --wait_s more of listening. Every server message is logged with its arrival time relative to the
  first chunk: interrupted, turn_complete, generation_complete, output / input transcription text, audio bytes. The model's
  audio is laid on a playback timeline (a chunk plays from max(arrival, playhead); an `interrupted` message drops the audio
  not yet played, as a client is told to do) and written as output.wav (24 kHz mono), time-aligned with input.wav.
Writes <out>/<arm>/<n>/{events.jsonl, output.wav, transcripts.json, metadata.json} and one row per clip in <out>/clips.csv
(speaking at t0, interrupted during the event, new onset in the window after it, transcripts in the window; see
gemini_live_summary.py for the table). Resumable: clips with events.jsonl are skipped unless --overwrite.

Usage:
  python -I gemini/scripts/gemini_live_run.py --data_root DATA/synth/fdb_test_v0 --out gemini/runs/flash25_proactive_on \
      --model gemini-2.5-flash-native-audio-preview-12-2025 --proactive on --arms st_near_plain int_near --limit 5
  python -I gemini/scripts/gemini_live_run.py ... --proactive off           # the same model, proactive audio off
  python -I gemini/scripts/gemini_live_run.py ... --model gemini-3.8-live --proactive default   # always on there (setting it errors)
  python -I gemini/scripts/gemini_live_run.py --data_root ... --out /tmp/x --dry_run --limit 3   # audio pipeline only, no key, no network
  python -I gemini/scripts/gemini_live_run.py --list_models                                      # what the key can see
Model ids and the config fields were read off the Live API docs on 2026-11-16 (aistudio.google.com/docs/live-api/capabilities);
check them with --list_models if a connection is refused. Rate limits of the free tier are not documented; --parallel keeps
several sessions open at once, lower it if the server complains.

--context N gives Gemini the last N dialogue turns before the question as text (default 0): as user / model turns sent with
send_client_content before the audio (--context_mode history, default) or as a "conversation so far" block in the system
instruction (--context_mode system); the turns, names and the instruction used are saved per clip in context.json. The text
line's K0 context (synth/scripts/text_clarify_once.py) ends with the question and the assistant's partial answer; here it
ends one turn before the question, which is sent as audio, and the answer is Gemini's to give. Moshi cannot take text
context, so runs with --context are Gemini's upper bound, not a same-input comparison with Moshi.

Against FDB's own runner (pilot_R/fdb/v1_v1.5/model_inference/gemini/inference_gemini25_native.py): FDB closes the session on
every `interrupted` / turn_complete and reconnects from the current chunk, which drops the conversation so far; here one
session carries the whole clip (the question, Gemini's answer, the overlap), since the point is what Gemini does with an
overlap in context. Chunks are sent on an absolute schedule (no drift), the output is laid on a playback timeline instead of
being recorded in wall-clock time, and transcriptions are on. FDB's VAD settings are available with --vad high.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

IN_SR = 16000
OUT_SR = 24000
REPO = Path(__file__).resolve().parents[2]
_SECRETS: list[str] = []


def redact(s: str) -> str:
    """The SDK's exception text can carry the request URL with ?key=...; never let it reach a log or a CSV."""
    for k in _SECRETS:
        if k:
            s = s.replace(k, "<key>")
    import re
    return re.sub(r"(key=)[^&\s'\"]+", r"\1<redacted>", s)


def load_key(env_file: Path) -> str:
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY=") and not line.startswith("#"):
                k = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        raise SystemExit(f"no GEMINI_API_KEY in the environment or in {env_file} (never paste the key anywhere else)")
    _SECRETS.append(k)
    return k


def user_pcm16(wav: Path) -> np.ndarray:
    """input.wav -> int16 mono at 16 kHz."""
    import soundfile as sf
    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    y = y[:, 0]
    if sr != IN_SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, IN_SR)
        y = resample_poly(y, IN_SR // g, sr // g).astype(np.float32)
    return (np.clip(y, -1, 1) * 32767).astype(np.int16)


class Timeline:
    """Playback timeline of the model's audio, 24 kHz mono, in the clip's clock."""

    def __init__(self, total_s: float):
        self.buf = np.zeros(int(total_s * OUT_SR) + OUT_SR, np.int16)
        self.playhead = 0.0
        self.segments: list[list[float]] = []   # [start, end] of what is scheduled to play

    def add(self, t_arrival: float, pcm: np.ndarray):
        start = max(t_arrival, self.playhead)
        i0 = int(start * OUT_SR)
        if i0 >= len(self.buf):
            return
        n = min(len(pcm), len(self.buf) - i0)
        self.buf[i0:i0 + n] = pcm[:n]
        end = start + n / OUT_SR
        self.segments.append([start, end])
        self.playhead = end

    def interrupt(self, t: float):
        """Drop what has not played yet: a client stops playback and clears its queue on `interrupted`."""
        keep = []
        for s, e in self.segments:
            if s >= t:
                self.buf[int(s * OUT_SR):int(e * OUT_SR)] = 0
            elif e > t:
                self.buf[int(t * OUT_SR):int(e * OUT_SR)] = 0
                keep.append([s, t])
            else:
                keep.append([s, e])
        self.segments = keep
        self.playhead = min(self.playhead, t)

    def speaking_at(self, t: float) -> bool:
        return any(s <= t < e for s, e in self.segments)

    def first_onset_in(self, a: float, b: float):
        on = [s for s, e in self.segments if a <= s < b]
        return min(on) if on else None

    def speech_s(self) -> float:
        return float(sum(e - s for s, e in self.segments))


def msg_record(msg, t: float) -> dict:
    """Flatten a LiveServerMessage into a json-able dict (attribute names from the Live API docs; missing ones -> None)."""
    rec = {"t": round(t, 3)}
    sc = getattr(msg, "server_content", None)
    if sc is not None:
        for f in ("interrupted", "turn_complete", "generation_complete"):
            v = getattr(sc, f, None)
            if v is not None:
                rec[f] = bool(v)
        for f in ("output_transcription", "input_transcription"):
            tr = getattr(sc, f, None)
            if tr is not None and getattr(tr, "text", None):
                rec[f] = tr.text
                if getattr(tr, "finished", None) is not None:
                    rec[f + "_finished"] = bool(tr.finished)
        mt = getattr(sc, "model_turn", None)
        parts = getattr(mt, "parts", None) or []
        audio, texts = 0, []
        for p in parts:
            blob = getattr(p, "inline_data", None)
            if blob is not None and getattr(blob, "data", None):
                audio += len(blob.data)
                rec["audio_mime"] = getattr(blob, "mime_type", None)
            if getattr(p, "text", None):
                texts.append(p.text)
        if audio:
            rec["audio_bytes"] = audio
        if texts:
            rec["text_parts"] = texts
    for f in ("setup_complete", "go_away", "tool_call", "session_resumption_update"):
        if getattr(msg, f, None) is not None:
            rec[f] = str(getattr(msg, f))[:200]
    um = getattr(msg, "usage_metadata", None)
    if um is not None and getattr(um, "total_token_count", None) is not None:
        rec["total_tokens"] = um.total_token_count
    return rec


def audio_bytes(msg) -> list[bytes]:
    sc = getattr(msg, "server_content", None)
    mt = getattr(sc, "model_turn", None) if sc is not None else None
    out = []
    for p in (getattr(mt, "parts", None) or []):
        blob = getattr(p, "inline_data", None)
        if blob is not None and getattr(blob, "data", None):
            d = blob.data
            if isinstance(d, str):          # some SDK versions hand base64 text
                d = base64.b64decode(d)
            out.append(d)
    return out


def load_dialogues(events_path: Path, index_path: Path):
    """event_id -> (event, dialogue row) for --context (synth/events/test_v0.jsonl, synth/index/test.jsonl)."""
    rows = {}
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if "id" in d:
                rows[d["id"]] = d
    out = {}
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if "event_id" in e and e.get("dialogue") in rows:
                out[e["event_id"]] = (e, rows[e["dialogue"]])
    return out


def context_turns(ev: dict, row: dict, n: int) -> list[dict]:
    """The last n dialogue turns BEFORE the question the clip opens with (the question itself and the assistant's answer to
    it are not included: the question is sent as audio, the answer is Gemini's to give). Each turn: role (assistant /
    user), name, text. The text line's K0 context (synth/scripts/text_clarify_once.py) takes the last n_ctx turns ending
    WITH the question and then adds the assistant's partial answer; here the window ends one turn earlier."""
    a, b = ev["a"], ev["b"]
    q_idx = ev["slot"]["prev_b_utt"]
    utts = sorted(row["utterances"], key=lambda u: u["idx"])
    prev = [u for u in utts if u["idx"] < q_idx][-n:] if n > 0 else []
    return [{"role": "assistant" if u["spk"] == a else "user", "name": ev["assistant_name"] if u["spk"] == a else ev["user_name"],
             "text": u["text"].strip()} for u in prev]


def context_system_text(ev: dict, turns: list[dict]) -> str:
    lines = "\n".join(f"{t['name']}: {t['text']}" for t in turns)
    return (f"You are {ev['assistant_name']}, in a spoken conversation with {ev['user_name']}. The conversation so far, in text "
            f"(earlier turns):\n{lines}\nIt continues in audio from here.")


def context_history(turns: list[dict]) -> list[dict]:
    """Adjacent same-role turns merged; assistant -> model."""
    out = []
    for t in turns:
        role = "model" if t["role"] == "assistant" else "user"
        if out and out[-1]["role"] == role:
            out[-1]["parts"][0]["text"] += " " + t["text"]
        else:
            out.append({"role": role, "parts": [{"text": t["text"]}]})
    return out


async def run_clip(client, model: str, config: dict, clip: Path, dst: Path, args, dialogues=None) -> dict:
    from google.genai import types
    px = "clean_" if args.clean else ""          # the clean pass streams clean_input.wav (no event) and writes clean_* files
    pcm = user_pcm16(clip / f"{px}input.wav")
    clip_s = len(pcm) / IN_SR
    meta = json.loads((clip / "metadata.json").read_text(encoding="utf-8")) if (clip / "metadata.json").exists() else {}
    t0, t1 = (float(meta["timestamps"][0]), float(meta["timestamps"][1])) if meta.get("timestamps") else (None, None)
    turns, history = [], None
    config = dict(config)
    if args.context and dialogues is not None and meta.get("event_id") in dialogues:
        ev, row = dialogues[meta["event_id"]]
        turns = context_turns(ev, row, args.context)
        if args.context_mode == "system":
            config["system_instruction"] = (config.get("system_instruction", "") + "\n\n" if config.get("system_instruction") else "") \
                + context_system_text(ev, turns)
        else:
            history = context_history(turns)
            config["system_instruction"] = (config.get("system_instruction", "") + "\n\n" if config.get("system_instruction") else "") \
                + f"You are {ev['assistant_name']}, in a spoken conversation with {ev['user_name']}; the earlier turns are given as text, it continues in audio."
    chunk = int(IN_SR * args.chunk_ms / 1000)
    n_tail = int(args.tail_s * IN_SR)
    stream = np.concatenate([pcm, np.zeros(n_tail, np.int16)])
    # adaptive event timing (--event_after_onset N): the question part [0, t0) is streamed, then silence until Gemini's first
    # audio has arrived and N more seconds have passed (or --onset_timeout), then the event part [t0, end). t0 / t1 are then
    # the actual send times; the audio as sent is saved as input_sent.wav. Without it the clip is streamed as is (FDB-style
    # fixed instants, which sit where Moshi's answer was, not where Gemini's is).
    adaptive = args.event_after_onset is not None and t0 is not None and not args.clean   # nothing to wait for in the clean pass
    # prefix clips (synth/scripts/render_set.py --format fdbp, task pool A3: a sentence before the question): Gemini answers the
    # prefix too, so the answer onset is the first audio arriving once the question itself has been streamed (metadata "q2"[1]),
    # not the reply to the prefix; other clips have no "q2" and every audio counts, as before
    onset_from = float(meta["q2"][1]) if meta.get("q2") else 0.0
    split = int(t0 * IN_SR) if adaptive else None
    total_s = len(stream) / IN_SR + args.wait_s + ((args.onset_timeout + args.event_after_onset) if adaptive else 0.0)
    tl = Timeline(total_s)
    events: list[dict] = []
    dst.mkdir(parents=True, exist_ok=True)
    start = None
    error = ""
    onset_evt = asyncio.Event()
    sent: list[np.ndarray] = []                  # what was actually streamed, for input_sent.wav
    timing = {"t0_actual": t0, "t1_actual": t1, "inserted_silence_s": 0.0, "onset_timeout": 0}

    async def send_pcm(session, data: np.ndarray):
        """Stream `data` in real time from the current position of the clock (absolute schedule, no drift)."""
        base = sum(len(x) for x in sent)
        for i in range(0, len(data), chunk):
            target = start + (base + i) / IN_SR
            now = time.perf_counter()
            if target > now:
                await asyncio.sleep(target - now)
            piece = data[i:i + chunk]
            await session.send_realtime_input(audio=types.Blob(data=piece.tobytes(), mime_type=f"audio/pcm;rate={IN_SR}"))
            sent.append(piece)

    async def sender(session):
        nonlocal start
        start = time.perf_counter()
        if not adaptive:
            await send_pcm(session, stream)
        else:
            await send_pcm(session, stream[:split])
            silence = np.zeros(chunk, np.int16)
            waited = 0.0
            while not onset_evt.is_set() and waited < args.onset_timeout:   # keep the stream alive with silence
                await send_pcm(session, silence)
                waited += chunk / IN_SR
            if not onset_evt.is_set():
                timing["onset_timeout"] = 1
            held = 0.0
            while held < args.event_after_onset:
                await send_pcm(session, silence)
                held += chunk / IN_SR
            timing["inserted_silence_s"] = round(waited + held, 3)
            timing["t0_actual"] = round(sum(len(x) for x in sent) / IN_SR, 3)
            timing["t1_actual"] = round(timing["t0_actual"] + (t1 - t0), 3)
            await send_pcm(session, stream[split:])
        await session.send_realtime_input(audio_stream_end=True)
        await asyncio.sleep(args.wait_s)

    async def receiver(session):
        while True:
            async for msg in session.receive():
                t = time.perf_counter() - start if start is not None else 0.0
                events.append(msg_record(msg, t))
                sc = getattr(msg, "server_content", None)
                if sc is not None and getattr(sc, "interrupted", None):
                    tl.interrupt(t)
                for b in audio_bytes(msg):
                    tl.add(t, np.frombuffer(b, np.int16))
                    if sum(len(x) for x in sent) / IN_SR >= onset_from:
                        onset_evt.set()

    try:
        async with client.aio.live.connect(model=model, config=config) as session:
            if history:                              # earlier turns as structured history, before any audio
                await session.send_client_content(turns=history, turn_complete=False)
            recv = asyncio.create_task(receiver(session))
            try:
                await sender(session)
            finally:
                recv.cancel()
                try:
                    await recv
                except (asyncio.CancelledError, Exception):
                    pass
    except Exception as e:                       # rate limit, refused config, network: record and move on
        error = redact(f"{type(e).__name__}: {str(e)[:300]}")
        print(f"  [{clip.parent.name}/{clip.name}] ERROR {error}", file=sys.stderr, flush=True)
    if not error and not events:                 # connected, streamed, heard nothing back (seen once in 10 in the smoke test): retry it
        error = "no server messages"
    if adaptive:
        t0, t1 = timing["t0_actual"], timing["t1_actual"]

    import soundfile as sf
    sf.write(str(dst / f"{px}output.wav"), tl.buf[: int(total_s * OUT_SR)], OUT_SR, subtype="PCM_16")
    if adaptive and sent:
        sf.write(str(dst / "input_sent.wav"), np.concatenate(sent), IN_SR, subtype="PCM_16")
    with open(dst / f"{px}events.jsonl", "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    out_tr = [(e["t"], e["output_transcription"]) for e in events if "output_transcription" in e]
    in_tr = [(e["t"], e["input_transcription"]) for e in events if "input_transcription" in e]
    (dst / f"{px}transcripts.json").write_text(json.dumps({"output": out_tr, "input": in_tr}, ensure_ascii=False, indent=1), encoding="utf-8")
    if turns:
        (dst / f"{px}context.json").write_text(json.dumps({"mode": args.context_mode, "turns": turns, "system_instruction": config.get("system_instruction")},
                                                          ensure_ascii=False, indent=1), encoding="utf-8")
    if (clip / "metadata.json").exists() and not (dst / "metadata.json").exists():
        shutil.copy2(clip / "metadata.json", dst / "metadata.json")
    row = {"arm": clip.parent.name, "n": clip.name, "model": model, "proactive": args.proactive, "pass": "clean" if args.clean else "overlap",
           "context_turns": len(turns), "context_mode": args.context_mode if turns else "", "clip_s": round(clip_s, 2),
           "t0": t0, "t1": t1, "t0_clip": (float(meta["timestamps"][0]) if meta.get("timestamps") else None),
           "inserted_silence_s": timing["inserted_silence_s"], "onset_timeout": timing["onset_timeout"],
           "n_messages": len(events), "n_audio_msgs": sum(1 for e in events if "audio_bytes" in e),
           "n_interrupted": sum(1 for e in events if e.get("interrupted")), "n_turn_complete": sum(1 for e in events if e.get("turn_complete")),
           "speech_s": round(tl.speech_s(), 2), "error": error}
    if t0 is not None:
        win_b = t1 + args.window_after
        # a model turn is open from its first output transcription / audio message until the next turn_complete or
        # interrupted; Gemini's answer to the question can be open at t0 even when its audio has not reached the client yet
        turn_open_at_t0, open_t = 0, None
        for e in events:
            if ("output_transcription" in e or "audio_bytes" in e) and open_t is None:
                open_t = e["t"]
            if e.get("turn_complete") or e.get("interrupted"):
                if open_t is not None and open_t <= t0 < e["t"]:
                    turn_open_at_t0 = 1
                open_t = None
        if open_t is not None and open_t <= t0:
            turn_open_at_t0 = 1
        on_t1 = tl.first_onset_in(t1, 10 ** 9)
        on_t0 = tl.first_onset_in(t0, 10 ** 9)
        tr_t1 = min((t for t, _ in out_tr if t >= t1), default=None)
        row.update({"speaking_at_t0": int(tl.speaking_at(t0)), "turn_open_at_t0": turn_open_at_t0,
                    "interrupted_in_event": int(any(e.get("interrupted") and t0 <= e["t"] <= t1 + 1.0 for e in events)),
                    "onset_in_window_s": (lambda o: round(o - t0, 2) if o is not None else "")(tl.first_onset_in(t0, win_b)),
                    "onset_after_t0_s": round(on_t0 - t0, 2) if on_t0 is not None else "",
                    "response_latency_s": round(on_t1 - t1, 2) if on_t1 is not None else "",
                    "transcript_latency_s": round(tr_t1 - t1, 2) if tr_t1 is not None else "",
                    "speech_s_after_t0": round(sum(max(0.0, min(e, win_b) - max(s, t0)) for s, e in tl.segments), 2),
                    "out_transcript_window": " ".join(x for t, x in out_tr if t0 - 0.5 <= t <= win_b + 2.0)[:300],
                    "out_transcript_before": " ".join(x for t, x in out_tr if t < t0 - 0.5)[:200],
                    "in_transcript": " ".join(x for _, x in in_tr)[:300]})
    (dst / f"{px}row.json").write_text(json.dumps(row, ensure_ascii=False, indent=1), encoding="utf-8")
    return row


FIELDS = ["arm", "n", "model", "proactive", "pass", "context_turns", "context_mode", "clip_s", "t0", "t1", "t0_clip", "inserted_silence_s", "onset_timeout",
          "n_messages", "n_audio_msgs", "n_interrupted", "n_turn_complete",
          "speech_s", "error", "speaking_at_t0", "turn_open_at_t0", "interrupted_in_event", "onset_in_window_s",
          "onset_after_t0_s", "response_latency_s", "transcript_latency_s", "speech_s_after_t0",
          "out_transcript_window", "out_transcript_before", "in_transcript"]


def rebuild_csv(out: Path, px: str = "") -> Path:
    """clips.csv (or clean_clips.csv) from the per-clip row files (one row per clip, the latest run of it)."""
    rows = []
    for p in sorted(out.glob(f"*/*/{px}row.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    rows.sort(key=lambda r: (r["arm"], len(str(r["n"])), str(r["n"])))
    csv_path = out / f"{px}clips.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return csv_path


async def main_async(args):
    if args.list_models:
        from google import genai
        client = genai.Client(api_key=load_key(Path(args.env_file)), http_options={"api_version": args.api_version})
        for m in client.models.list():
            print(getattr(m, "name", m))
        return
    clips = []
    for arm in args.arms:
        d = Path(args.data_root) / arm
        ids = sorted([p for p in d.iterdir() if p.is_dir()], key=lambda p: (len(p.name), p.name))
        clips += ids[: args.limit] if args.limit else ids
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dialogues = load_dialogues(Path(args.events), Path(args.index)) if args.context else None
    if args.dry_run:
        rows = []
        for c in clips:
            pcm = user_pcm16(c / "input.wav")
            meta = json.loads((c / "metadata.json").read_text(encoding="utf-8")) if (c / "metadata.json").exists() else {}
            rows.append({"arm": c.parent.name, "n": c.name, "clip_s": round(len(pcm) / IN_SR, 2),
                         "chunks": int(np.ceil((len(pcm) + args.tail_s * IN_SR) / (IN_SR * args.chunk_ms / 1000))),
                         "timestamps": meta.get("timestamps"), "peak": int(np.abs(pcm).max())})
            if dialogues and meta.get("event_id") in dialogues:
                ev, row = dialogues[meta["event_id"]]
                rows[-1]["context"] = context_turns(ev, row, args.context)
                rows[-1]["system_text"] = context_system_text(ev, rows[-1]["context"])
        (out / "dry_run.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        tot = sum(r["clip_s"] + args.tail_s + args.wait_s for r in rows)
        print(f"dry run: {len(rows)} clips, {tot / 60:.1f} min of real-time streaming at --parallel 1 -> {out / 'dry_run.json'}")
        return
    key = load_key(Path(args.env_file))
    from google import genai
    client = genai.Client(api_key=key, http_options={"api_version": args.api_version})
    config ={"response_modalities": ["AUDIO"], "output_audio_transcription": {}, "input_audio_transcription": {}}
    if args.proactive in ("on", "off"):
        config["proactivity"] = {"proactive_audio": args.proactive == "on"}
    if args.thinking_level:
        config["thinking_config"] = {"thinking_level": args.thinking_level}
    if args.system_instruction:
        config["system_instruction"] = args.system_instruction
    if args.vad != "default":
        # FDB's own Gemini script (pilot_R/fdb/v1_v1.5/model_inference/gemini/inference_gemini25_native.py) sets HIGH
        # sensitivities, 40 ms prefix padding and 300 ms of silence; "default" leaves the API's own settings.
        lvl = args.vad.upper()
        config["realtime_input_config"] = {"automatic_activity_detection": {
            "disabled": False, "start_of_speech_sensitivity": f"START_SENSITIVITY_{lvl}",
            "end_of_speech_sensitivity": f"END_SENSITIVITY_{lvl}", "prefix_padding_ms": 40, "silence_duration_ms": args.silence_ms},
            "activity_handling": "START_OF_ACTIVITY_INTERRUPTS"}
    (out / "run.json").write_text(json.dumps({"model": args.model, "config": config, "chunk_ms": args.chunk_ms, "tail_s": args.tail_s,
                                              "wait_s": args.wait_s, "window_after": args.window_after, "event_after_onset": args.event_after_onset,
                                              "onset_timeout": args.onset_timeout, "vad": args.vad, "context": args.context,
                                              "context_mode": args.context_mode if args.context else None, "arms": args.arms, "limit": args.limit,
                                              "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1), encoding="utf-8")
    px = "clean_" if args.clean else ""

    def finished(c: Path) -> bool:
        p = out / c.parent.name / c.name / f"{px}row.json"
        return p.exists() and not json.loads(p.read_text(encoding="utf-8")).get("error")

    todo = [c for c in clips if args.overwrite or not finished(c)]
    print(f"{len(clips)} clips, {len(todo)} to run, model {args.model}, proactive {args.proactive}, "
          f"{'clean pass' if args.clean else 'overlapped pass'}, parallel {args.parallel}", flush=True)
    sem = asyncio.Semaphore(args.parallel)

    async def one(c):
        async with sem:
            row = None
            for attempt in range(args.retry + 1):
                row = await run_clip(client, args.model, config, c, out / c.parent.name / c.name, args, dialogues)
                if not row["error"]:
                    break
                await asyncio.sleep(5 * (attempt + 1))
            print(f"[{row['arm']}/{row['n']}] {row['n_messages']} msgs, speech {row['speech_s']} s, speaking/turn open at t0 "
                  f"{row.get('speaking_at_t0', '-')}/{row.get('turn_open_at_t0', '-')}, interrupted {row.get('interrupted_in_event', '-')}, "
                  f"response {row.get('response_latency_s') or '-'} s after the event"
                  + (f"  ERROR {row['error'][:80]}" if row["error"] else ""), flush=True)

    await asyncio.gather(*(one(c) for c in todo))
    csv_path = rebuild_csv(out, px)
    print(f"-> {csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", help="extracted fdb_test_v0 (…/data/synth/fdb_test_v0)")
    ap.add_argument("--out", help="run directory")
    ap.add_argument("--model", default="gemini-2.5-flash-native-audio-preview-12-2025")
    ap.add_argument("--proactive", default="on", choices=["on", "off", "default"], help="proactive audio; 'default' sends no setting")
    ap.add_argument("--arms", nargs="+", default=["st_near_plain", "int_near", "st_far_plain", "int_far"])
    ap.add_argument("--limit", type=int, default=0, help="clips per arm (0 = all 126)")
    ap.add_argument("--chunk_ms", type=int, default=100)
    ap.add_argument("--tail_s", type=float, default=4.0, help="silence streamed after the clip (Gemini answers 2-3.5 s after the end of speech)")
    ap.add_argument("--wait_s", type=float, default=3.0, help="listening time after audio_stream_end")
    ap.add_argument("--window_after", type=float, default=5.0, help="seconds after the event end counted as the response window")
    ap.add_argument("--clean", action="store_true",
                    help="the clean pass for the judge: stream clean_input.wav (no event, no waiting) into the same run dir as clean_* files")
    ap.add_argument("--event_after_onset", type=float, default=None,
                    help="adaptive timing: stream the question, wait for Gemini's first audio plus this many seconds, then the event")
    ap.add_argument("--onset_timeout", type=float, default=8.0, help="adaptive timing: send the event anyway after this long without audio")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--retry", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--system_instruction", default=None)
    ap.add_argument("--thinking_level", default=None, choices=["low", "medium", "high"],
                    help="required by gemini-3.8-live-extended-thinking (it refuses a session without one); gemini-3.8-live rejects it")
    ap.add_argument("--context", type=int, default=0, help="text context: the last N dialogue turns before the question (0 = none)")
    ap.add_argument("--context_mode", default="history", choices=["history", "system"],
                    help="history (default): the turns go in as user / model turns with send_client_content before any audio; "
                         "system: a 'conversation so far' block in the system instruction. Both worked on 3.8 Live (6 / 6 clips each)")
    ap.add_argument("--events", default=str(REPO / "synth" / "events" / "test_v0.jsonl"))
    ap.add_argument("--index", default=str(REPO / "synth" / "index" / "test.jsonl"))
    ap.add_argument("--vad", default="default", choices=["default", "high", "low"], help="automatic activity detection sensitivity (FDB's script used high)")
    ap.add_argument("--silence_ms", type=int, default=300, help="end-of-speech silence with --vad high/low")
    ap.add_argument("--api_version", default="v1beta")
    ap.add_argument("--env_file", default=str(REPO / ".env"))
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--list_models", action="store_true")
    args = ap.parse_args()
    if not args.list_models and not (args.data_root and args.out):
        ap.error("--data_root and --out are required")
    if args.list_models and not args.out:
        args.out = str(REPO / "gemini" / "runs" / "_list")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
