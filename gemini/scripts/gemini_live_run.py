#!/usr/bin/env python3
"""Gemini Live over our synthetic test set (design/task_pool.md A1): stream the user channel of each clip to a Live session
at real-time pace and record what comes back, so Gemini's proactive audio can be read on the same near-field cells as Moshi.

Key: GEMINI_API_KEY from the environment, else from --env_file (KEY=VALUE lines; default <repo>/.env, git-ignored). The key
is never printed. Dependencies: google-genai, numpy, soundfile, scipy (gemini/requirements.txt). No GPU.

Data: an extracted fdb_test_v0 (the archive F:/Learn/ece6256finalproject/ice/data_synth_fdb_test_v0.tar unpacks to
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


def load_key(env_file: Path) -> str:
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY=") and not line.startswith("#"):
                k = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        raise SystemExit(f"no GEMINI_API_KEY in the environment or in {env_file} (never paste the key anywhere else)")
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


async def run_clip(client, model: str, config: dict, clip: Path, dst: Path, args) -> dict:
    from google.genai import types
    pcm = user_pcm16(clip / "input.wav")
    clip_s = len(pcm) / IN_SR
    meta = json.loads((clip / "metadata.json").read_text(encoding="utf-8")) if (clip / "metadata.json").exists() else {}
    t0, t1 = (float(meta["timestamps"][0]), float(meta["timestamps"][1])) if meta.get("timestamps") else (None, None)
    chunk = int(IN_SR * args.chunk_ms / 1000)
    n_tail = int(args.tail_s * IN_SR)
    stream = np.concatenate([pcm, np.zeros(n_tail, np.int16)])
    total_s = len(stream) / IN_SR + args.wait_s
    tl = Timeline(total_s)
    events: list[dict] = []
    dst.mkdir(parents=True, exist_ok=True)
    start = None
    error = ""

    async def sender(session):
        nonlocal start
        start = time.perf_counter()
        for i in range(0, len(stream), chunk):
            target = start + i / IN_SR
            now = time.perf_counter()
            if target > now:
                await asyncio.sleep(target - now)
            await session.send_realtime_input(audio=types.Blob(data=stream[i:i + chunk].tobytes(), mime_type=f"audio/pcm;rate={IN_SR}"))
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

    try:
        async with client.aio.live.connect(model=model, config=config) as session:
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
        error = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"  [{clip.parent.name}/{clip.name}] ERROR {error}", file=sys.stderr, flush=True)

    import soundfile as sf
    sf.write(str(dst / "output.wav"), tl.buf[: int((clip_s + args.tail_s) * OUT_SR)], OUT_SR, subtype="PCM_16")
    with open(dst / "events.jsonl", "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    out_tr = [(e["t"], e["output_transcription"]) for e in events if "output_transcription" in e]
    in_tr = [(e["t"], e["input_transcription"]) for e in events if "input_transcription" in e]
    (dst / "transcripts.json").write_text(json.dumps({"output": out_tr, "input": in_tr}, ensure_ascii=False, indent=1), encoding="utf-8")
    if (clip / "metadata.json").exists() and not (dst / "metadata.json").exists():
        shutil.copy2(clip / "metadata.json", dst / "metadata.json")
    row = {"arm": clip.parent.name, "n": clip.name, "model": model, "proactive": args.proactive, "clip_s": round(clip_s, 2),
           "t0": t0, "t1": t1, "n_messages": len(events), "n_audio_msgs": sum(1 for e in events if "audio_bytes" in e),
           "n_interrupted": sum(1 for e in events if e.get("interrupted")), "n_turn_complete": sum(1 for e in events if e.get("turn_complete")),
           "speech_s": round(tl.speech_s(), 2), "error": error}
    if t0 is not None:
        win_b = t1 + args.window_after
        row.update({"speaking_at_t0": int(tl.speaking_at(t0)),
                    "interrupted_in_event": int(any(e.get("interrupted") and t0 <= e["t"] <= t1 + 1.0 for e in events)),
                    "onset_in_window_s": (lambda o: round(o - t0, 2) if o is not None else "")(tl.first_onset_in(t0, win_b)),
                    "speech_s_after_t0": round(sum(max(0.0, min(e, win_b) - max(s, t0)) for s, e in tl.segments), 2),
                    "out_transcript_window": " ".join(x for t, x in out_tr if t0 - 0.5 <= t <= win_b + 2.0)[:300],
                    "out_transcript_before": " ".join(x for t, x in out_tr if t < t0 - 0.5)[:200],
                    "in_transcript": " ".join(x for _, x in in_tr)[:300]})
    return row


async def main_async(args):
    clips = []
    for arm in args.arms:
        d = Path(args.data_root) / arm
        ids = sorted([p for p in d.iterdir() if p.is_dir()], key=lambda p: (len(p.name), p.name))
        clips += ids[: args.limit] if args.limit else ids
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        rows = []
        for c in clips:
            pcm = user_pcm16(c / "input.wav")
            meta = json.loads((c / "metadata.json").read_text(encoding="utf-8")) if (c / "metadata.json").exists() else {}
            rows.append({"arm": c.parent.name, "n": c.name, "clip_s": round(len(pcm) / IN_SR, 2),
                         "chunks": int(np.ceil((len(pcm) + args.tail_s * IN_SR) / (IN_SR * args.chunk_ms / 1000))),
                         "timestamps": meta.get("timestamps"), "peak": int(np.abs(pcm).max())})
        (out / "dry_run.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        tot = sum(r["clip_s"] + args.tail_s + args.wait_s for r in rows)
        print(f"dry run: {len(rows)} clips, {tot / 60:.1f} min of real-time streaming at --parallel 1 -> {out / 'dry_run.json'}")
        return
    key = load_key(Path(args.env_file))
    from google import genai
    client = genai.Client(api_key=key, http_options={"api_version": args.api_version})
    if args.list_models:
        for m in client.models.list():
            print(getattr(m, "name", m))
        return
    config = {"response_modalities": ["AUDIO"], "output_audio_transcription": {}, "input_audio_transcription": {}}
    if args.proactive in ("on", "off"):
        config["proactivity"] = {"proactive_audio": args.proactive == "on"}
    if args.system_instruction:
        config["system_instruction"] = args.system_instruction
    (out / "run.json").write_text(json.dumps({"model": args.model, "config": config, "chunk_ms": args.chunk_ms, "tail_s": args.tail_s,
                                              "wait_s": args.wait_s, "arms": args.arms, "limit": args.limit, "date": time.strftime("%Y-%m-%d %H:%M")},
                                             indent=1), encoding="utf-8")
    csv_path = out / "clips.csv"
    done = set()
    if csv_path.exists():
        done = {(r["arm"], r["n"]) for r in csv.DictReader(open(csv_path, newline="", encoding="utf-8")) if not r.get("error")}
    todo = [c for c in clips if args.overwrite or (c.parent.name, c.name) not in done]
    print(f"{len(clips)} clips, {len(todo)} to run, model {args.model}, proactive {args.proactive}, parallel {args.parallel}", flush=True)
    sem = asyncio.Semaphore(args.parallel)
    fields = None
    lock = asyncio.Lock()

    async def one(c):
        nonlocal fields
        async with sem:
            row = None
            for attempt in range(args.retry + 1):
                row = await run_clip(client, args.model, config, c, out / c.parent.name / c.name, args)
                if not row["error"]:
                    break
                await asyncio.sleep(5 * (attempt + 1))
            async with lock:
                new = not csv_path.exists() or csv_path.stat().st_size == 0
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    if fields is None:
                        fields = ["arm", "n", "model", "proactive", "clip_s", "t0", "t1", "n_messages", "n_audio_msgs", "n_interrupted", "n_turn_complete",
                                  "speech_s", "error", "speaking_at_t0", "interrupted_in_event", "onset_in_window_s", "speech_s_after_t0",
                                  "out_transcript_window", "out_transcript_before", "in_transcript"]
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                    if new:
                        w.writeheader()
                    w.writerow(row)
            print(f"[{row['arm']}/{row['n']}] {row['n_messages']} msgs, speech {row['speech_s']} s, at t0 {row.get('speaking_at_t0', '-')}, "
                  f"interrupted {row.get('interrupted_in_event', '-')}, onset +{row.get('onset_in_window_s', '-')} s"
                  + (f"  ERROR {row['error'][:80]}" if row["error"] else ""), flush=True)

    await asyncio.gather(*(one(c) for c in todo))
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
    ap.add_argument("--tail_s", type=float, default=3.0, help="silence streamed after the clip")
    ap.add_argument("--wait_s", type=float, default=2.0, help="listening time after audio_stream_end")
    ap.add_argument("--window_after", type=float, default=3.0, help="seconds after the event end counted as the response window")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--retry", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--system_instruction", default=None)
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
