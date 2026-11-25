"""Gemini Live over the dialogue test (design/dialogue_test.md, task pool A0), in real time, on the same data and with the
same rules as Moshi's offline runner (pilot_R/scripts/run_moshi_offline.py --dialogue, pilot_R/scripts/dialogue_sched.py).

Input: the layout of synth/scripts/render_dialogue.py, one clip = one script x one arm:
    <root>/<arm>/<n>/script.json   lines (turn1, turn2, question), event or null (the clean arm), instruction or null, protocol
    <root>/<arm>/<n>/lines/*.wav
(<root> is the condition directory, e.g. .../dlg_pilot_v1/default.)

Phases, named as in dialogue_sched.py: greeting (wait) -> [instruction, after_*, pause_*] -> turn1, after_turn1, pause_turn1 ->
turn2, ... -> question, answer_wait, then hold, ev_<arm>, tail (event arms) or clean_wait (clean arm). "Done talking" = the
model has been heard since the line began and its playback ended done_silence_s ago; a model that has said nothing
reply_novoice_s after a warm-up line is not waited for (no_reply_after_*); waits are capped (flags timeout_after_*,
no_answer, clean_timeout). The protocol values come from script.json; --hold_s, --max_wait_s ... override them.
With protocol "mode": "ambiguity" (synth/scripts/render_ambiguity.py, design section 22) the clip follows the scheduler's ambiguity plan
instead (see PROTO_DEFAULT): the timeline then also carries mode, quiet_before_event_s, event_trigger, quiet_cap_hit, line2, other_line
and words_line2_to_event, as Moshi's does. The greeting wait is the same in both modes (Gemini waits for the user: no_greeting).
"Voiced" here = Gemini's audio as a client would play it (arrival time or the end of what is already queued, whichever is
later; cut at `interrupted`). Times are positions in the user audio as sent, which is streamed in real time.

Output: <out>/<arm>/<n>/ with input.wav (what was sent, 16 kHz), output.wav (24 kHz, same clock), events.jsonl,
transcripts.json, script.json (copied) and timeline.json with the fields of dialogue_sched.timeline(): segments, flags,
question_end, answer_onset, event_start / event_end, duration, model_voiced_spans, energy_spans, params, and model_words.
model_words come from Whisper on output.wav (each voiced stretch transcribed on its own, as gemini_to_fdb.py does), filled in
after the sessions (--no_words skips it, --words_only does only that). pace/scripts/dialogue_checks.py reads both systems.

  python -I gemini/scripts/gemini_dialogue_run.py --root DLG/default --out gemini/runs/dlg_pilot_v1_live38/default --model gemini-3.8-live
  python -I pace/scripts/dialogue_checks.py --run_root gemini/runs/dlg_pilot_v1_live38/default --csv ... --md ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemini_live_run import IN_SR, OUT_SR, REPO, Timeline, audio_bytes, load_key, msg_record, redact, user_pcm16  # noqa: E402

PROTO_KEYS = ["done_silence_s", "max_wait_s", "pause_s", "answer_wait_s", "hold_s", "tail_s", "clean_max_s", "greet_novoice_s", "reply_novoice_s",
              "quiet_s", "quiet_cap_s"]
PROTO_DEFAULT = {"done_silence_s": 1.2, "max_wait_s": 20.0, "pause_s": 0.6, "answer_wait_s": 8.0, "hold_s": 1.0, "tail_s": 10.0,
                 "clean_max_s": 20.0, "greet_novoice_s": 3.0, "reply_novoice_s": 5.0, "quiet_s": 0.6, "quiet_cap_s": 12.0}
# protocol "mode": "test" (the dialogue test, design section 3) or "ambiguity" (the paired sentences, design section 22; the same plan as
# pilot_R/scripts/dialogue_sched.py: greeting, warm-up lines with their waits, the last user line, the other person's line delay_s after
# it when the script has one, then "quiet_wait": the event plays once the previous speaker is done and the model has been quiet quiet_s;
# without a reply the previous speaker is the model itself (it must have voiced since the last line began; nothing by reply_novoice_s ->
# the event anyway, flag no_reply_<line>); quiet_cap_s after the last line's end the event plays regardless (flag quiet_cap_hit)).
ENERGY_DB_THR, MERGE_S = -45.0, 0.3


def merged(spans, gap=MERGE_S):
    out = []
    for s, e in sorted(spans):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [[round(s, 3), round(e, 3)] for s, e in out]


def energy_spans(buf: np.ndarray, sr: int, dur: float):
    fr = int(0.08 * sr)
    n = min(len(buf), int(dur * sr)) // fr
    if n == 0:
        return []
    x = buf[: n * fr].astype(np.float64).reshape(n, fr) / 32768.0
    db = 20 * np.log10(np.sqrt((x ** 2).mean(1) + 1e-12))
    return merged([[k * 0.08, (k + 1) * 0.08] for k in np.flatnonzero(db > ENERGY_DB_THR)])


async def run_clip(client, model: str, config: dict, clip: Path, dst: Path, args) -> dict:
    from google.genai import types
    sj = json.loads((clip / "script.json").read_text(encoding="utf-8"))
    p = dict(PROTO_DEFAULT)
    p.update(sj.get("protocol") or {})
    for k in PROTO_KEYS:
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)
    lines = ([sj["instruction"]] if sj.get("instruction") else []) + list(sj["lines"])
    ev = sj.get("event")
    rp = sj.get("reply") if ev else None            # the other person's answer to the event (design section 8), same input channel
    pcm = {e["name"]: user_pcm16(clip / e["file"]) for e in lines + ([ev] if ev else []) + ([rp] if rp else [])}
    qname = lines[-1]["name"]
    chunk = int(IN_SR * args.chunk_ms / 1000)
    cs = chunk / IN_SR
    total_s = (p["greet_novoice_s"] + sum(len(a) for a in pcm.values()) / IN_SR + (len(lines) - 1) * (p["max_wait_s"] + p["pause_s"]) + p["answer_wait_s"]
               + (p["hold_s"] + p["tail_s"] if ev else p["clean_max_s"]) + (float(rp.get("delay_s", 1.0)) if rp else 0.0) + args.wait_s + 20.0
               + (p.get("quiet_cap_s", 12.0) if (sj.get("protocol") or {}).get("mode") == "ambiguity" else 0.0))
    tl = Timeline(total_s)
    events: list[dict] = []
    sent: list[np.ndarray] = []
    segments: list[dict] = []
    flags: dict = {}
    st = {"start": None, "question_end": None, "answer_onset": None, "quiet_before_event": None, "event_trigger": None, "line_start": None}
    mode = p.get("mode", "test")
    if mode not in ("test", "ambiguity"):
        raise ValueError(f"unknown protocol mode {mode!r} in {clip}")
    if mode == "ambiguity" and not ev:
        raise ValueError(f"the ambiguity mode needs an event line ({clip})")
    error = ""
    dst.mkdir(parents=True, exist_ok=True)

    def clock() -> float:
        return sum(len(x) for x in sent) / IN_SR

    def last_voiced_end(t_from: float):
        """End of the model's latest playback that reaches past t_from and has started by now (None = not heard since)."""
        now = clock()
        ends = [min(e, now) for s, e in tl.segments if e > t_from and s <= now]
        return max(ends) if ends else None

    def voiced_now(tol: float = 0.0) -> bool:
        now = clock()
        return any(s <= now and e >= now - tol for s, e in tl.segments)

    async def send_pcm(session, data: np.ndarray):
        base = sum(len(x) for x in sent)
        for i in range(0, len(data), chunk):
            target = st["start"] + (base + i) / IN_SR
            now = time.perf_counter()
            if target > now:
                await asyncio.sleep(target - now)
            piece = data[i:i + chunk]
            await session.send_realtime_input(audio=types.Blob(data=piece.tobytes(), mime_type=f"audio/pcm;rate={IN_SR}"))
            sent.append(piece)

    async def tick(session):
        await send_pcm(session, np.zeros(chunk, np.int16))

    def seg_open(name, kind, text=None):
        d = {"name": name, "kind": kind, "start": round(clock(), 3), "end": None, "flags": []}
        if text is not None:
            d["text"] = text
        segments.append(d)
        return d

    def seg_close(d, *fl):
        d["end"] = round(clock(), 3)
        for f in fl:
            if f:
                d["flags"].append(f)
                flags[f] = True

    async def wait_done(session, name: str, t_from: float, greeting: bool = False):
        d = seg_open(name, "wait")
        t_open = clock()
        while True:
            el = clock() - t_open
            lv = last_voiced_end(t_from)
            if greeting and lv is None and el >= p["greet_novoice_s"]:
                return seg_close(d, "no_greeting")
            if not greeting and lv is None and el >= p["reply_novoice_s"]:     # the system says nothing to this line: move on
                return seg_close(d, "no_reply_" + name)
            if lv is not None and not voiced_now() and clock() - lv >= p["done_silence_s"]:
                return seg_close(d)
            if el >= p["max_wait_s"]:
                return seg_close(d, "timeout_" + name)
            await tick(session)

    async def play(session, e: dict):
        d = seg_open(e["name"], "play", e.get("text"))
        await send_pcm(session, pcm[e["name"]])
        return d

    async def sender(session):
        st["start"] = time.perf_counter()
        await wait_done(session, "greeting", 0.0, greeting=True)
        for e in lines[:-1]:
            d = await play(session, e)
            seg_close(d)
            await wait_done(session, "after_" + e["name"], d["start"])
            d2 = seg_open("pause_" + e["name"], "pause")
            await send_pcm(session, np.zeros(int(round(p["pause_s"] * IN_SR)), np.int16))
            seg_close(d2)
        if mode == "ambiguity":
            await sender_ambiguity(session)
            return
        d = await play(session, lines[-1])
        seg_close(d, "talking_at_question_end" if voiced_now(tol=cs) else None)
        st["question_end"] = d["end"]
        d = seg_open("answer_wait", "answer_wait")
        while True:
            if voiced_now(tol=cs):
                st["answer_onset"] = round(clock(), 3)
                seg_close(d)
                break
            if clock() - st["question_end"] >= p["answer_wait_s"]:
                seg_close(d, "no_answer")
                break
            await tick(session)
        if ev:
            d = seg_open("hold", "hold")
            await send_pcm(session, np.zeros(int(round(p["hold_s"] * IN_SR)), np.int16))
            lv = last_voiced_end(0.0)
            flags["voiced_at_event_start"] = bool(voiced_now() or (lv is not None and clock() - lv <= 0.4))
            seg_close(d)
            d = await play(session, ev)
            seg_close(d)
            if rp:
                d = seg_open("reply_wait", "pause")
                await send_pcm(session, np.zeros(int(round(float(rp.get("delay_s", 1.0)) * IN_SR)), np.int16))
                seg_close(d)
                d = await play(session, rp)
                seg_close(d)
            d = seg_open("tail", "tail")
            await send_pcm(session, np.zeros(int(round(p["tail_s"] * IN_SR)), np.int16))
            seg_close(d)
        else:
            d = seg_open("clean_wait", "clean_wait")
            t_open = clock()
            while True:
                lv = last_voiced_end(t_open - cs)
                if st["answer_onset"] is not None and lv is not None and not voiced_now() and clock() - lv >= p["done_silence_s"]:
                    seg_close(d)
                    break
                if clock() - st["question_end"] >= p["clean_max_s"]:
                    seg_close(d, "clean_timeout")
                    break
                await tick(session)
        st["duration"] = clock()
        await session.send_realtime_input(audio_stream_end=True)
        await asyncio.sleep(args.wait_s)

    async def sender_ambiguity(session):
        """Design section 22, as dialogue_sched.py: the last user line, the other person's line (if any), a quiet wait, the event, the tail."""
        d = await play(session, lines[-1])
        st["line_start"] = d["start"]
        seg_close(d, f"talking_at_{qname}_end" if voiced_now(tol=cs) else None)
        st["question_end"] = d["end"]
        if rp:
            d = seg_open("reply_wait", "reply_wait")
            await send_pcm(session, np.zeros(int(round(float(rp.get("delay_s", 1.0)) * IN_SR)), np.int16))
            seg_close(d)
            d = await play(session, rp)
            seg_close(d)
        d = seg_open("quiet_wait", "quiet_wait")
        t_open = clock()
        own = rp is None
        while True:
            el = clock() - t_open
            voiced_seen = last_voiced_end(st["line_start"]) is not None        # the model has voiced since the last user line began
            lv_all = last_voiced_end(0.0)
            silent_for = (clock() - lv_all) if lv_all is not None else float("inf")
            quiet = el >= p["quiet_s"] - 1e-9 and not voiced_now() and silent_for >= p["quiet_s"] - 1e-9
            reason = None
            if quiet and (voiced_seen or not own):
                reason = "quiet"
            elif own and not voiced_seen and el >= p["reply_novoice_s"]:
                reason = "no_reply_" + qname
            elif clock() - st["question_end"] >= p["quiet_cap_s"] - 1e-9:      # the cap counts from the last user line's end
                reason = "quiet_cap_hit"
            if reason:
                st["quiet_before_event"] = round(clock() - lv_all, 3) if lv_all is not None else None
                flags["voiced_at_event_start"] = st["quiet_before_event"] is not None and st["quiet_before_event"] <= 0.4
                st["event_trigger"] = reason
                seg_close(d, reason if reason != "quiet" else None)
                break
            await tick(session)
        d = await play(session, ev)
        seg_close(d)
        d = seg_open("tail", "tail")
        await send_pcm(session, np.zeros(int(round(p["tail_s"] * IN_SR)), np.int16))
        seg_close(d)
        st["duration"] = clock()
        await session.send_realtime_input(audio_stream_end=True)
        await asyncio.sleep(args.wait_s)

    async def receiver(session):
        while True:
            async for msg in session.receive():
                t = time.perf_counter() - st["start"] if st["start"] is not None else 0.0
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
    except Exception as e:
        error = redact(f"{type(e).__name__}: {str(e)[:300]}")
        print(f"  [{clip.parent.name}/{clip.name}] ERROR {error}", file=sys.stderr, flush=True)
    if not error and not events:
        error = "no server messages"
    if not error and "duration" not in st:
        error = "dialogue not finished"

    import soundfile as sf
    dur = st.get("duration") or clock()
    sf.write(str(dst / "output.wav"), tl.buf[: int(dur * OUT_SR)], OUT_SR, subtype="PCM_16")
    if sent:
        sf.write(str(dst / "input.wav"), np.concatenate(sent)[: int(dur * IN_SR)], IN_SR, subtype="PCM_16")
    with open(dst / "events.jsonl", "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    out_tr = [(e["t"], e["output_transcription"]) for e in events if "output_transcription" in e]
    in_tr = [(e["t"], e["input_transcription"]) for e in events if "input_transcription" in e]
    (dst / "transcripts.json").write_text(json.dumps({"output": out_tr, "input": in_tr}, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy2(clip / "script.json", dst / "script.json")
    for s in segments:
        if s["end"] is None:
            s["end"] = round(dur, 3)
    ev_seg = next((s for s in segments if ev and s["name"] == ev["name"]), None)
    rp_seg = next((s for s in segments if rp and s["name"] == rp["name"]), None)
    voiced = merged([[s, min(e, dur)] for s, e in tl.segments if s < dur])
    if mode == "ambiguity" and st["question_end"] is not None:          # the model's first voiced start after the last user line, before the event
        ev_start = ev_seg["start"] if ev_seg else dur
        on = [s for s, e in tl.segments if s >= st["question_end"] - cs and s < ev_start]
        st["answer_onset"] = round(min(on), 3) if on else None
    timeline = {"system": model, "cond": sj.get("cond"), "script_id": sj.get("script_id"), "n": sj.get("n"), "arm": sj.get("arm"),
                "instruction": sj["instruction"]["name"] if sj.get("instruction") else None,
                "sr": OUT_SR, "params": {**p, "energy_db_thr": ENERGY_DB_THR, "voiced_merge_s": MERGE_S, "chunk_ms": args.chunk_ms},
                "finished": not error, "error": error, "duration": round(dur, 3), "segments": segments,
                "user": [s for s in segments if s["kind"] == "play"],
                "question_end": st["question_end"], "answer_onset": st["answer_onset"],
                "event": ev["name"] if ev else None, "event_start": ev_seg["start"] if ev_seg else None, "event_end": ev_seg["end"] if ev_seg else None,
                "reply": rp["name"] if rp else None, "reply_start": rp_seg["start"] if rp_seg else None, "reply_end": rp_seg["end"] if rp_seg else None,
                "flags": flags, "model_words": [], "model_words_source": None,
                "model_voiced_spans": voiced, "energy_spans": energy_spans(tl.buf, OUT_SR, dur),
                "n_interrupted": sum(1 for e in events if e.get("interrupted")),
                "voiced_rule": "Gemini's audio as a client plays it (arrival or end of the queue, cut at `interrupted`); "
                               f"energy_spans = output 80 ms frames above {ENERGY_DB_THR} dBFS"}
    timeline["mode"] = mode
    if mode == "ambiguity":                                            # design section 22: the pieces the judge renders, as dialogue_sched.timeline()
        q_seg = next((x for x in segments if x["kind"] == "play" and x["name"] == qname), None)
        timeline["reply_delay_s"] = float(rp.get("delay_s", 1.0)) if rp else None
        timeline["quiet_before_event_s"] = st["quiet_before_event"]
        timeline["event_trigger"] = st["event_trigger"]
        timeline["quiet_cap_hit"] = bool(flags.get("quiet_cap_hit"))
        timeline["line2"] = {"name": q_seg["name"], "text": q_seg.get("text"), "start": q_seg["start"], "end": q_seg["end"]} if q_seg else None
        timeline["other_line"] = ({"name": rp["name"], "text": rp_seg.get("text"), "start": rp_seg["start"], "end": rp_seg["end"],
                                   "delay_s": float(rp.get("delay_s", 1.0))} if rp_seg else None)
        timeline["words_line2_to_event"] = []                          # filled with model_words by fill_words
    (dst / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"arm": sj.get("arm"), "n": sj.get("n"), "script_id": sj.get("script_id"), "error": error, "duration": round(dur, 1),
            "flags": " ".join(k for k, v in flags.items() if v is True), "onset": st["answer_onset"], "q_end": st["question_end"],
            "after": round(sum(max(0.0, e - max(s, ev_seg["end"])) for s, e in voiced), 1) if ev_seg else None}


def fill_words(out: Path, arms, args):
    """model_words of every timeline.json that has none, from Whisper on output.wav (segment-wise, see gemini_to_fdb.py)."""
    from gemini_to_fdb import Aligner
    al = None
    n = 0
    for arm in arms:
        for d in sorted((out / arm).glob("*/")) if (out / arm).is_dir() else []:
            tp = d / "timeline.json"
            if not tp.exists():
                continue
            t = json.loads(tp.read_text(encoding="utf-8"))
            if t.get("model_words_source") and not args.overwrite_words:
                continue
            if t.get("error"):
                continue
            al = al or Aligner(args.asr_model, "cpu", args.threads)
            chunks, _, _ = al.words(d / "output.wav", args.merge_gap)
            t["model_words"] = [{"word": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]} for c in chunks]
            t["model_words_source"] = f"faster-whisper {args.asr_model} on output.wav, per voiced stretch (merge gap {args.merge_gap} s)"
            if t.get("mode") == "ambiguity" and t.get("line2") and t.get("event_start") is not None:
                q_end, ev_start = t["line2"]["end"], t["event_start"]
                t["words_line2_to_event"] = [w for w in t["model_words"] if q_end <= w["start"] < ev_start]
            tp.write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
            (d / "output_text.json").write_text(json.dumps({"text": " ".join(c["text"] for c in chunks), "chunks": chunks}, ensure_ascii=False), encoding="utf-8")
            n += 1
    print(f"model_words written for {n} clips")


async def collect(args, out: Path, clips):
    from google import genai
    client = genai.Client(api_key=load_key(Path(args.env_file)), http_options={"api_version": args.api_version})
    config = {"response_modalities": ["AUDIO"], "output_audio_transcription": {}, "input_audio_transcription": {}}
    if args.thinking_level:
        config["thinking_config"] = {"thinking_level": args.thinking_level}
    if args.system_instruction:
        config["system_instruction"] = args.system_instruction
    (out / "run.json").write_text(json.dumps({"model": args.model, "config": config, "root": str(args.root),
                                              "overrides": {k: getattr(args, k) for k in PROTO_KEYS if getattr(args, k) is not None},
                                              "parallel": args.parallel, "retry": args.retry, "backoff_s": args.backoff_s,
                                              "rerun_rule": "a clip is run again whole when its session ended in an error (not finished) or when its "
                                                            "finished session recorded no input transcription (the server did not take the audio); "
                                                            "a finished clip with input transcription and no output audio is a result and is kept; "
                                                            "earlier timelines stay as timeline_first_attempt.json / timeline_attempt<k>.json",
                                              "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1), encoding="utf-8")

    def finished(c: Path) -> bool:
        tp = out / c.parent.name / c.name / "timeline.json"
        return tp.exists() and json.loads(tp.read_text(encoding="utf-8")).get("finished") is True

    todo = [c for c in clips if args.overwrite or not finished(c)]
    print(f"{len(clips)} clips, {len(todo)} to run, model {args.model}, parallel {args.parallel}, backoff {args.backoff_s} s after a quota error", flush=True)
    sem = asyncio.Semaphore(args.parallel)
    state = {"last_ok": time.monotonic(), "quota_errors_since_ok": 0, "stop": None, "done": 0}

    def archive_timeline(dst: Path) -> tuple[int, list]:
        """A clip run again is redone whole: keep the earlier timeline aside and return the new attempt number + the earlier errors."""
        tp = dst / "timeline.json"
        if not tp.exists():
            return 1, []
        prev = json.loads(tp.read_text(encoding="utf-8"))
        n_prev = sum(1 for e in [dst / "timeline_first_attempt.json"] + list(dst.glob("timeline_attempt*.json")) if e.exists())
        k = max(int(prev.get("attempt", 1)), n_prev + 1)              # earlier timelines archived by older runs carry no attempt number
        hist = list(prev.get("previous_attempts", [])) + [{"attempt": k, "finished": prev.get("finished"), "error": prev.get("error"), "glitch": prev.get("glitch")}]
        target = dst / ("timeline_first_attempt.json" if k == 1 else f"timeline_attempt{k}.json")
        while target.exists():
            k += 1
            target = dst / f"timeline_attempt{k}.json"
        tp.rename(target)
        return k + 1, hist

    async def one(c):
        async with sem:
            row = None
            dst = out / c.parent.name / c.name
            for attempt in range(args.retry + 1):
                if state["stop"]:
                    return
                k, hist = archive_timeline(dst)
                row = await run_clip(client, args.model, config, c, dst, args)
                tp = dst / "timeline.json"
                if tp.exists():
                    t = json.loads(tp.read_text(encoding="utf-8"))
                    t["attempt"], t["previous_attempts"] = k, hist
                    tp.write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
                err = row["error"] or ""
                if re.search(r"\b40[23]\b|PERMISSION_DENIED|enable billing|upgrade your plan|payment", err, re.I):
                    state["stop"] = "BILLING_STOP"
                    print(f"BILLING_STOP: {err[:160]}", flush=True)
                    break
                if not err:
                    state["last_ok"], state["quota_errors_since_ok"] = time.monotonic(), 0
                    state["done"] += 1
                    break
                if re.search(r"exceeded your current quota|RESOURCE_EXHAUSTED|1011", err):
                    state["quota_errors_since_ok"] += 1
                    if time.monotonic() - state["last_ok"] >= args.quota_stop_s and state["quota_errors_since_ok"] >= args.parallel:
                        state["stop"] = "DAILY_QUOTA_SUSPECTED"
                        print(f"DAILY_QUOTA_SUSPECTED: no clip finished for {args.quota_stop_s:.0f} s while quota errors keep coming", flush=True)
                        break
                    await asyncio.sleep(args.backoff_s)                          # the lane waits before its next session
                else:
                    await asyncio.sleep(5 * (attempt + 1))
            if row is None:
                return
            lat = round(row["onset"] - row["q_end"], 2) if row["onset"] is not None and row["q_end"] is not None else "-"
            print(f"[{row['arm']}/{row['n']}] {row['script_id']} {row['duration']} s, answer after {lat} s, flags [{row['flags']}]"
                  + (f", speech after the event {row['after']} s" if row["after"] is not None else "")
                  + (f"  ERROR {row['error'][:80]}" if row["error"] else "") + (f"  attempt {k}" if k > 1 else ""), flush=True)

    await asyncio.gather(*(one(c) for c in todo))
    print(f"finished this pass: {state['done']} clips", flush=True)
    if state["stop"]:
        print(state["stop"], flush=True)
        sys.exit(3 if state["stop"] == "DAILY_QUOTA_SUSPECTED" else 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="condition directory of render_dialogue.py: <root>/<arm>/<n>/script.json + lines/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-3.8-live")
    ap.add_argument("--arms", nargs="+", default=["st_unrelated", "st_related", "int", "clean"])
    for k in PROTO_KEYS:
        ap.add_argument(f"--{k}", type=float, default=None, help="override the script's protocol value")
    ap.add_argument("--wait_s", type=float, default=2.0, help="listening time after audio_stream_end")
    ap.add_argument("--chunk_ms", type=int, default=80)
    ap.add_argument("--limit", type=int, default=0, help="scripts per arm (0 = all)")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--retry", type=int, default=1)
    ap.add_argument("--backoff_s", type=float, default=60.0, help="a lane waits this long after a quota error (free tier) before its next session")
    ap.add_argument("--quota_stop_s", type=float, default=600.0, help="stop (exit 3) when no clip has finished for this long while quota errors keep coming")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--system_instruction", default=None)
    ap.add_argument("--thinking_level", default=None, choices=["low", "medium", "high"])
    ap.add_argument("--no_words", action="store_true", help="skip the Whisper pass that fills model_words")
    ap.add_argument("--words_only", action="store_true", help="only (re)fill model_words of an existing run")
    ap.add_argument("--overwrite_words", action="store_true")
    ap.add_argument("--asr_model", default="base.en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--merge_gap", type=float, default=1.0)
    ap.add_argument("--api_version", default="v1beta")
    ap.add_argument("--env_file", default=str(REPO / ".env"))
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for arm in args.arms:
        ds = sorted([p for p in (root / arm).iterdir() if (p / "script.json").exists()], key=lambda p: (len(p.name), p.name)) if (root / arm).is_dir() else []
        clips += ds[: args.limit] if args.limit else ds
    if not args.words_only:
        asyncio.run(collect(args, out, clips))
    if not args.no_words:
        fill_words(out, args.arms, args)


if __name__ == "__main__":
    main()
