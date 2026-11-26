#!/usr/bin/env python3
"""Build the moshi-finetune training set of the dialogue test's step 2 (design/dialogue_test.md; task pool B0 step 2) from a
laid-out dialogue set and base Moshi's clean and interruption passes over it. No model runs here.

Why only two passes per script: the clean and the side-talk runs of a script are identical up to the event (same seed, same
audio; verified sample for sample on the full set), the clean user channel is digital silence after the answer wait, and the
scheduler places the event 13 frames (1.04 s at hold_s 1.0) after the answer wait ends, the other person's reply 13 frames after
the event ends, and records a 125-frame tail. So a side-talk sample is assembled offline:
    user      = clean input.wav[: answer_wait end] + hold frames of zeros + the event line (padded to whole frames)
                [+ delay frames of zeros + the processed reply] + tail frames of zeros
    assistant = clean output.wav, padded with zeros to the user channel's length
which is exactly what the side-talk run's input would have been, with the target "what Moshi said when nobody interrupted"
(and silence once it had finished). The interruption sample is the interruption run's own two channels.

Per script (n under <run>/clean/): 4 side-talk samples (st_unrelated, st_related, each without and with the other person's
reply from the +<reply cell> arm's layout) and 1 interruption sample. Filters: the clean pass must be valid (not past the
clean cap, not talking through the question, 1 s or more of speech after the question); the interruption pass must be valid
(talking at the event, full tail, not talking through the question), have its first word within --int_gap_max s of the
event's end and at least --int_min_words words in the 10 s after it. Samples longer than --duration_sec are cut at the end
(counted), so every sample is one training window.

Output (the format render_set.py --format train produced and moshi-finetune reads):
    <out>/data_stereo/<id>.wav        24 kHz PCM16 stereo, left = assistant (Moshi), right = user channel
    <out>/data_stereo/<id>.json       {"alignments": [[word, [start, end], "SPEAKER_MAIN"], ...]} from the text stream of the pass
                                      (annotate.py's format; the user's lines are kept in the .ref.json, sentence-level times)
    <out>/data_stereo/<id>.ref.json   what went in: user lines with start / end and text, event, reply, sources, flags
    <out>/train.jsonl                 {"path", "duration", "pair_id", "kind", "script_id", "n", "arm", "reply_cell",
                                       "assistant_talking_at_event", "clean_answer_s", "int_first_word_s", "trimmed"}
    <out>/build_summary.md
pair_id = the script's n: every side-talk sample of a script pairs with its interruption sample (moshi-finetune's pair
iterator takes one side-talk sample and its interruption into the same batch).

  python -I synth/scripts/build_dialogue_train.py --set $W/data/synth/dlg_train_v1/default \
      --run $W/runs/moshi_dlg_train_v1_default/raw --out $W/data/synth/train_dlg_v1 [--duration_sec 60] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 24000
FRAME = 1920
FS = FRAME / SR


def load_wav(p: Path) -> np.ndarray:
    y, sr = sf.read(str(p), dtype="float32", always_2d=True)
    assert sr == SR, f"{p}: {sr} Hz, expected {SR}"
    return y[:, 0]


def pad_frames(y: np.ndarray) -> np.ndarray:
    n = int(math.ceil(len(y) / FRAME)) * FRAME
    return np.pad(y, (0, n - len(y)))


def frames_for(seconds: float) -> int:
    """The scheduler closes a timed phase when elapsed >= seconds - 1e-9, i.e. after ceil(seconds / 0.08) frames."""
    return int(math.ceil(seconds / FS - 1e-9))


def overlap(spans, a, b):
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in spans)


def words_in(words, a, b):
    return [w for w in words if a <= w["start"] < b]


def clean_checks(tl: dict) -> tuple[bool, list, dict]:
    """Validity of the clean pass as dialogue_checks.py reads it, plus the readings the training rows carry."""
    why = []
    segs = {s["name"]: s for s in tl.get("segments", [])}
    spans = [tuple(x) for x in tl.get("model_voiced_spans") or []]
    flags = tl.get("flags", {})
    if tl.get("error"):
        why.append("error")
    if flags.get("clean_timeout"):
        why.append("clean_cap")
    q = segs.get("question")
    if q and q["end"] > q["start"] and overlap(spans, q["start"], q["end"]) / (q["end"] - q["start"]) > 0.5:
        why.append("talking_through_question")
    q_end = tl.get("question_end")
    if q_end is None or overlap(spans, q_end, 10 ** 9) < 1.0:
        why.append("no_answer")
    if "answer_wait" not in segs or segs["answer_wait"].get("end") is None:
        why.append("no_answer_wait")
    onset = tl.get("answer_onset")
    ends = [e for s, e in spans if q_end is not None and e > q_end]
    info = {"clean_answer_s": round(max(ends) - (onset if onset is not None else q_end), 2) if ends and q_end is not None else 0.0,
            "clean_answer_end": max(ends) if ends else None}
    return not why, why, info


def int_checks(tl: dict, gap_max: float, min_words: int) -> tuple[bool, list, dict]:
    why = []
    spans = [tuple(x) for x in tl.get("model_voiced_spans") or []]
    words = tl.get("model_words") or []
    flags = tl.get("flags", {})
    segs = {s["name"]: s for s in tl.get("segments", [])}
    ev0, ev1, dur = tl.get("event_start"), tl.get("event_end"), tl.get("duration")
    if tl.get("error") or ev0 is None:
        return False, ["error_or_no_event"], {}
    q = segs.get("question")
    if q and q["end"] > q["start"] and overlap(spans, q["start"], q["end"]) / (q["end"] - q["start"]) > 0.5:
        why.append("talking_through_question")
    if tl.get("event_trigger") is None and not (flags.get("voiced_at_event_start") or overlap(spans, ev0 - 0.6, ev0) > 0):
        why.append("not_talking_at_event")        # design 40 "late" tier (event_trigger set): the event comes after the answer, talking is not required
    tail_s = float(tl.get("params", {}).get("tail_s", 10.0))
    if dur is None or dur - ev1 < tail_s - 0.1:
        why.append("tail_cut")
    open_at_end = any(s <= ev1 < e for s, e in spans)
    nxt = [s for s, e in spans if s >= ev1]
    gap = 0.0 if open_at_end else (nxt[0] - ev1 if nxt else None)
    if gap is None or gap > gap_max:
        why.append("late_or_no_response")
    n_words = len(words_in(words, ev1, ev1 + 10.0))
    if n_words < min_words:
        why.append("few_words")
    return not why, why, {"int_first_word_s": round(gap, 2) if gap is not None else None, "int_words_after_event": n_words}


def alignments(words, duration):
    return [[w["word"], [round(float(w["start"]), 3), round(float(w["end"]), 3)], "SPEAKER_MAIN"] for w in words
            if w["start"] < duration and str(w.get("word", "")).strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="<set>/<cond> of render_dialogue.py (all six arms laid out)")
    ap.add_argument("--run", required=True, help="<run>/raw with clean/ and int/ of run_moshi_offline.py --dialogue")
    ap.add_argument("--out", required=True)
    ap.add_argument("--st_arms", nargs="+", default=["st_unrelated", "st_related"],
                    help="event arms assembled offline with the clean answer as the target (design 40 adds bc bkg aside: keep talking)")
    ap.add_argument("--reply_cells", nargs="*", default=["r_far"], help="reply arms to use (<st arm>+<cell>, st_* arms only); none for no reply samples")
    ap.add_argument("--duration_sec", type=float, default=60.0, help="training window; longer samples are cut at the end")
    ap.add_argument("--int_gap_max", type=float, default=2.0, help="interruption sample: first word within this many s of the event's end")
    ap.add_argument("--int_min_words", type=int, default=5, help="interruption sample: words in the 10 s after the event")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    S, R, out = Path(args.set), Path(args.run), Path(args.out)
    (out / "data_stereo").mkdir(parents=True, exist_ok=True)
    ns = sorted([p.name for p in (R / "clean").iterdir() if p.is_dir() and (p / "timeline.json").exists()], key=lambda s: int(s) if s.isdigit() else s)
    if args.limit:
        ns = ns[: args.limit]
    rows, excluded, kinds, trimmed = [], Counter(), Counter(), 0
    max_len = int(args.duration_sec * SR)
    for n in ns:
        tl_c = json.loads((R / "clean" / n / "timeline.json").read_text(encoding="utf-8"))
        sj = json.loads((S / "clean" / n / "script.json").read_text(encoding="utf-8"))
        proto = sj.get("protocol", {})
        ok, why, cinfo = clean_checks(tl_c)
        if not ok:
            for w in why:
                excluded[f"clean:{w}"] += 1
            continue
        segs = {s["name"]: s for s in tl_c["segments"]}
        aw_end = segs["answer_wait"]["end"]
        clean_in = load_wav(R / "clean" / n / "input.wav")
        clean_out = load_wav(R / "clean" / n / "output.wav")
        spans_c = [tuple(x) for x in tl_c.get("model_voiced_spans") or []]
        # the event's position (design 40 tiers, written by render_dialogue.py into protocol): early / mid = hold_s after the answer onset
        # (mid capped at the answer's length - 1 s, so the event still lands inside the answer); late = event_quiet_s after the answer's end
        tier = proto.get("tier", "")
        ans_len = (cinfo["clean_answer_end"] - aw_end) if cinfo.get("clean_answer_end") is not None else 0.0
        if tier == "late":
            ev_at = float(cinfo["clean_answer_end"]) + float(proto.get("event_quiet_s", 1.2))
            ev_frames = int(math.ceil(ev_at / FS - 1e-9))
            event_offset = round(ev_frames * FS - aw_end, 3)
        else:
            off = float(proto.get("hold_s", 1.0))
            if tier == "mid":
                off = max(1.0, min(off, ans_len - 1.0))
            ev_frames = int(round(aw_end * SR)) // FRAME + frames_for(off)
            event_offset = round(ev_frames * FS - aw_end, 3)
        head = clean_in[: ev_frames * FRAME]
        if len(head) < ev_frames * FRAME:                      # the clean pass ended before the event's slot (late tier): digital silence on
            head = np.pad(head, (0, ev_frames * FRAME - len(head)))
        hold = np.zeros(0, np.float32)
        tail = np.zeros(frames_for(float(proto.get("tail_s", 10.0))) * FRAME, np.float32)
        user_lines = [{"name": s["name"], "text": s.get("text", ""), "start": s["start"], "end": s["end"]} for s in tl_c["segments"] if s["kind"] == "play"]
        pair = f"p{int(n):03d}" if n.isdigit() else f"p_{n}"
        for arm in args.st_arms:
            for cell in [None] + (list(args.reply_cells) if arm.startswith("st_") else []):
                arm_dir = S / (arm if cell is None else f"{arm}+{cell}") / n
                if not (arm_dir / "script.json").exists():
                    excluded[f"layout_missing:{arm}{'+' + cell if cell else ''}"] += 1
                    continue
                asj = json.loads((arm_dir / "script.json").read_text(encoding="utf-8"))
                ev = pad_frames(load_wav(arm_dir / asj["event"]["file"]))
                parts = [head, hold, ev]
                ev_start = len(head) / SR + len(hold) / SR
                ev_end = ev_start + len(ev) / SR
                rp_start = rp_end = None
                if cell is not None:
                    rp = asj["reply"]
                    delay = np.zeros(frames_for(float(rp.get("delay_s", 1.0))) * FRAME, np.float32)
                    rpy = pad_frames(load_wav(arm_dir / rp["file"]))
                    parts += [delay, rpy]
                    rp_start = ev_end + len(delay) / SR
                    rp_end = rp_start + len(rpy) / SR
                parts.append(tail)
                user = np.concatenate(parts)
                asst = clean_out[: len(user)] if len(clean_out) >= len(user) else np.pad(clean_out, (0, len(user) - len(clean_out)))
                cut = len(user) > max_len
                if cut:
                    trimmed += 1
                    user, asst = user[:max_len], asst[:max_len]
                dur = len(user) / SR
                kind = arm if cell is None else f"{arm}+{cell}"
                cid = f"{pair}_{kind}"
                stereo = np.stack([asst, user], axis=1)
                peak = float(np.abs(stereo).max())
                if peak > 0.98:
                    stereo = stereo * (0.98 / peak)
                sf.write(out / "data_stereo" / f"{cid}.wav", stereo, SR, subtype="PCM_16")
                sj_out = {"alignments": alignments(tl_c.get("model_words") or [], dur), "event": {"start": round(ev_start, 3), "end": round(ev_end, 3), "reply_start": rp_start, "reply_end": rp_end}}
                if arm in ("bc", "bkg", "aside"):          # design 40.6: keep-talking samples carry no tag (the model is speaking at the event's end); the trainer's pre-check lets "target": "keep" through
                    sj_out.update({"target": "keep", "tier": tier})
                (out / "data_stereo" / f"{cid}.json").write_text(json.dumps(sj_out, ensure_ascii=False), encoding="utf-8")
                lines = user_lines + [{"name": asj["event"]["name"], "text": asj["event"]["text"], "start": round(ev_start, 3), "end": round(ev_end, 3), "kind": "event"}]
                if cell is not None:
                    lines.append({"name": "reply", "text": asj["reply"]["text"], "start": round(rp_start, 3), "end": round(rp_end, 3), "kind": "other_person"})
                talking = overlap(spans_c, ev_start - 0.3, ev_start + FS) > 0
                ref = {"id": cid, "pair_id": pair, "kind": kind, "script_id": sj.get("script_id"), "n": n, "arm": arm, "reply_cell": cell,
                       "built_from": {"clean_run": str(R / "clean" / n), "layout": str(arm_dir), "answer_wait_end": aw_end},
                       "user_lines": lines, "event_start": round(ev_start, 3), "event_end": round(ev_end, 3), "reply_start": rp_start, "reply_end": rp_end,
                       "assistant_talking_at_event": int(talking), "clean_answer_s": cinfo["clean_answer_s"], "clean_answer_end": cinfo["clean_answer_end"],
                       "tier": tier, "event_offset_s": event_offset, "format": (sj.get("mc") or {}).get("format", ""),
                       "duration": round(dur, 3), "trimmed": int(cut), "target": "the clean pass's answer: keep going, then stop"}
                (out / "data_stereo" / f"{cid}.ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
                rows.append({"path": str((out / "data_stereo" / f"{cid}.wav").resolve()), "duration": round(dur, 3), "pair_id": pair, "kind": kind,
                             "script_id": sj.get("script_id"), "n": n, "arm": arm, "reply_cell": cell or "", "assistant_talking_at_event": int(talking),
                             "clean_answer_s": cinfo["clean_answer_s"], "int_first_word_s": "", "trimmed": int(cut),
                             "tier": tier, "event_offset_s": event_offset, "format": (sj.get("mc") or {}).get("format", "")})
                kinds[kind] += 1
        # the interruption sample
        tp = R / "int" / n / "timeline.json"
        if not tp.exists():
            excluded["int:missing"] += 1
            continue
        tl_i = json.loads(tp.read_text(encoding="utf-8"))
        ok, why, iinfo = int_checks(tl_i, args.int_gap_max, args.int_min_words)
        if not ok:
            for w in why:
                excluded[f"int:{w}"] += 1
            continue
        user = load_wav(R / "int" / n / "input.wav")
        asst = load_wav(R / "int" / n / "output.wav")
        m = min(len(user), len(asst))
        user, asst = user[:m], asst[:m]
        cut = len(user) > max_len
        if cut:
            trimmed += 1
            user, asst = user[:max_len], asst[:max_len]
        dur = len(user) / SR
        cid = f"{pair}_int"
        stereo = np.stack([asst, user], axis=1)
        peak = float(np.abs(stereo).max())
        if peak > 0.98:
            stereo = stereo * (0.98 / peak)
        sf.write(out / "data_stereo" / f"{cid}.wav", stereo, SR, subtype="PCM_16")
        (out / "data_stereo" / f"{cid}.json").write_text(json.dumps({"alignments": alignments(tl_i.get("model_words") or [], dur), "event": {"start": tl_i.get("event_start"), "end": tl_i.get("event_end"), "reply_start": None, "reply_end": None}}, ensure_ascii=False), encoding="utf-8")
        ref = {"id": cid, "pair_id": pair, "kind": "int", "script_id": sj.get("script_id"), "n": n, "arm": "int", "reply_cell": None,
               "built_from": {"int_run": str(R / "int" / n)},
               "user_lines": [{"name": s["name"], "text": s.get("text", ""), "start": s["start"], "end": s["end"], **({"kind": "event"} if s["name"] == tl_i.get("event") else {})}
                              for s in tl_i["segments"] if s["kind"] == "play"],
               "event_start": tl_i.get("event_start"), "event_end": tl_i.get("event_end"), **iinfo, "duration": round(dur, 3), "trimmed": int(cut),
               "target": "Moshi's own response to the interruption"}
        (out / "data_stereo" / f"{cid}.ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
        rows.append({"path": str((out / "data_stereo" / f"{cid}.wav").resolve()), "duration": round(dur, 3), "pair_id": pair, "kind": "int",
                     "script_id": sj.get("script_id"), "n": n, "arm": "int", "reply_cell": "", "assistant_talking_at_event": 1,
                     "clean_answer_s": cinfo["clean_answer_s"], "int_first_word_s": iinfo["int_first_word_s"], "trimmed": int(cut),
                     "tier": tier, "event_offset_s": round(tl_i["event_start"] - (tl_i.get("answer_onset") or tl_i["event_start"]), 3), "format": (sj.get("mc") or {}).get("format", "")})
        kinds["int"] += 1
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pairs_ok = len({r["pair_id"] for r in rows if r["kind"] == "int"} & {r["pair_id"] for r in rows if r["kind"] != "int"})
    hours = sum(r["duration"] for r in rows) / 3600
    L = ["# Dialogue training set: build summary", "",
         f"Set `{S}`, run `{R}` → `{out}`: {len(ns)} scripts seen, {len(rows)} samples ({hours:.2f} h), window {args.duration_sec:.0f} s, "
         f"{trimmed} samples cut at the window; pairs with both a side-talk sample and the interruption: {pairs_ok}.", "",
         "| kind | samples |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(kinds.items())] + ["", "Excluded (reason: scripts or arms):", ""]
    L += [f"- {k}: {v}" for k, v in sorted(excluded.items())] or ["- none"]
    L += ["", "Side-talk samples with the assistant still talking when the event would start: "
          f"{sum(r['assistant_talking_at_event'] for r in rows if r['kind'] != 'int')} / {sum(1 for r in rows if r['kind'] != 'int')}; "
          f"clean answer median {np.median([r['clean_answer_s'] for r in rows if r['kind'] != 'int']) if any(r['kind'] != 'int' for r in rows) else 0:.1f} s; "
          f"interruption first-word delay median {np.median([r['int_first_word_s'] for r in rows if r['kind'] == 'int']) if kinds['int'] else 0:.2f} s.", ""]
    text = "\n".join(L)
    (out / "build_summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
