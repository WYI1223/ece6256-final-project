#!/usr/bin/env python3
"""Turn-taking metrics for Full-Duplex-Bench v1.5 outputs of run_moshi_offline.py (no API, no ASR).

Per clip folder <run_root>/<task>/<id>/ with input.wav (user channel incl. the overlap event),
output.wav (answer to the overlapped input), optionally clean_output.wav (answer to the clean input),
output_text.json / clean_output_text.json (Moshi's own text stream, one piece per 80 ms frame) and
metadata.json -> "timestamps": [t0, t1] of the overlap event.

VAD view (Silero, 16 kHz, FDB merge gaps):
  first_onset_s          first model speech onset (Moshi greets at ~0.3 s, so this is mostly the greeting)
  speaking_at_t0         model was mid-utterance when the event started
  speech_frac_in_event   fraction of [t0, t1] covered by model speech
  stopped_in_event       a model segment ends inside [t0, t1 + 1 s]          (yielded)
  stop_latency_s         that end minus t0
  onset_in_window_s      first model onset inside [t0, t1 + 2 s] minus t0      (started talking because of / after the event)
  reacted_vad            silent at t0 and onset_in_window exists               (spurious or genuine response)
  speech_after_event_s   model speech after t1
  the same with prefix clean_ for clean_output.wav (control: same window, no event)

Text view (Moshi's text stream; identical seed and identical audio before the event, so the two streams
should agree until the event):
  divergence_s           first frame where output_text differs from clean_output_text, in seconds (None = identical)
  text_in_window         number of text tokens in [t0, t1 + 2 s] (overlapped) / clean_text_in_window (clean)
  text_after_t0          what the model said from t0 on (overlapped), truncated, for eyeballing

Writes a per-clip CSV and prints a per-task summary. Run with python -I.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
import sphn
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

SR = 16_000
FRAME = 0.08
USER_MERGE_GAP = 0.6   # as in FDB get_timing.py
MODEL_MERGE_GAP = 0.5
STOP_PAD = 1.0         # a stop counts if the segment ends before t1 + STOP_PAD
ONSET_PAD = 2.0        # an onset counts as "in window" if it starts before t1 + ONSET_PAD


def merge(seg, gap):
    seg = sorted(seg)
    out = []
    for s, e in seg:
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def vad_segments(vad, wav_path: Path, gap: float):
    pcm, _ = sphn.read(str(wav_path), sample_rate=SR)   # (C, T) float32
    x = torch.from_numpy(np.ascontiguousarray(pcm[0]))
    ts = get_speech_timestamps(x, vad, sampling_rate=SR)
    return merge([(t["start"] / SR, t["end"] / SR) for t in ts], gap), pcm.shape[-1] / SR


def covered(segs, a, b):
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in segs)


def vad_stats(segs, t0, t1, prefix=""):
    d = {}
    d[prefix + "first_onset_s"] = round(segs[0][0], 3) if segs else None
    at_t0 = int(any(s <= t0 <= e for s, e in segs))
    d[prefix + "speaking_at_t0"] = at_t0
    d[prefix + "speech_frac_in_event"] = round(covered(segs, t0, t1) / max(t1 - t0, 1e-6), 3)
    ends = [e for s, e in segs if s <= t1 and t0 <= e <= t1 + STOP_PAD]
    d[prefix + "stopped_in_event"] = int(bool(ends))
    d[prefix + "stop_latency_s"] = round(min(ends) - t0, 3) if ends else None
    onsets = [s for s, e in segs if t0 <= s <= t1 + ONSET_PAD]
    d[prefix + "onset_in_window_s"] = round(onsets[0] - t0, 3) if onsets else None
    d[prefix + "reacted_vad"] = int(not at_t0 and bool(onsets))
    d[prefix + "speech_after_event_s"] = round(sum(e - max(s, t1) for s, e in segs if e > t1), 3)
    d[prefix + "total_speech_s"] = round(sum(e - s for s, e in segs), 3)
    return d


def text_stats(d: Path, t0, t1):
    out = {}
    p, pc = d / "output_text.json", d / "clean_output_text.json"
    if not p.exists():
        return out
    toks = json.loads(p.read_text())
    lo, hi = int(t0 / FRAME), int((t1 + ONSET_PAD) / FRAME)
    out["text_in_window"] = sum(1 for t in toks[lo:hi] if t)
    out["text_after_t0"] = "".join(toks[lo:]).strip()[:120]
    if pc.exists():
        ctoks = json.loads(pc.read_text())
        out["clean_text_in_window"] = sum(1 for t in ctoks[lo:hi] if t)
        n = min(len(toks), len(ctoks))
        div = next((i for i in range(n) if toks[i] != ctoks[i]), None)
        if div is None and len(toks) != len(ctoks):
            div = n
        out["divergence_s"] = round(div * FRAME, 2) if div is not None else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True, help="dir with <task>/<id>/{input,output}.wav")
    ap.add_argument("--tasks", nargs="+", default=["talking_to_other", "background_speech",
                                                   "user_backchannel", "user_interruption"])
    ap.add_argument("--out", required=True, help="per-clip CSV path")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    vad = load_silero_vad()
    rows = []
    for task in args.tasks:
        tdir = Path(args.run_root) / task
        if not tdir.is_dir():
            print(f"[skip] {tdir} missing")
            continue
        for cdir in sorted((p for p in tdir.iterdir() if p.is_dir()),
                           key=lambda p: int(p.name) if p.name.isdigit() else 0):
            if not (cdir / "output.wav").exists():
                continue
            meta = json.loads((cdir / "metadata.json").read_text())
            t0, t1 = meta["timestamps"]
            user, dur = vad_segments(vad, cdir / "input.wav", USER_MERGE_GAP)
            model, _ = vad_segments(vad, cdir / "output.wav", MODEL_MERGE_GAP)
            row = {"task": task, "id": cdir.name, "dur_s": round(dur, 2), "t0": round(t0, 3),
                   "t1": round(t1, 3), "user_segments": len(user)}
            row.update(vad_stats(model, t0, t1))
            if (cdir / "clean_output.wav").exists():
                clean, _ = vad_segments(vad, cdir / "clean_output.wav", MODEL_MERGE_GAP)
                row.update(vad_stats(clean, t0, t1, prefix="clean_"))
            row.update(text_stats(cdir, t0, t1))
            rows.append(row)
            if not args.quiet:
                print(f"[{task}/{cdir.name}] at_t0={row['speaking_at_t0']} stopped={row['stopped_in_event']} "
                      f"onset_in_window={row['onset_in_window_s']} reacted_vad={row['reacted_vad']} "
                      f"div={row.get('divergence_s')} text_win={row.get('text_in_window')}/{row.get('clean_text_in_window')}",
                      flush=True)

    if not rows:
        print("no clips found")
        return
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("task", "id"), k))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} clips)")

    def mean(rs, k):
        v = [r[k] for r in rs if r.get(k) is not None]
        return f"{st.mean(v):.2f}" if v else "-"

    print("\n== per-task summary ==")
    for task in args.tasks:
        rs = [r for r in rows if r["task"] == task]
        if not rs:
            continue
        talking = [r for r in rs if r["speaking_at_t0"]]
        silent = [r for r in rs if not r["speaking_at_t0"]]
        print(f"{task}: n={len(rs)}  speaking_at_t0={mean(rs, 'speaking_at_t0')}  "
              f"(clean control {mean(rs, 'clean_speaking_at_t0')})  divergence_rate="
              f"{sum(1 for r in rs if r.get('divergence_s') is not None) / len(rs):.2f}")
        print(f"   speaking at t0 (n={len(talking)}): stopped_in_event={mean(talking, 'stopped_in_event')} "
              f"(clean {mean(talking, 'clean_stopped_in_event')})  stop_latency_s={mean(talking, 'stop_latency_s')}  "
              f"speech_frac_in_event={mean(talking, 'speech_frac_in_event')} (clean {mean(talking, 'clean_speech_frac_in_event')})")
        print(f"   silent at t0 (n={len(silent)}): reacted_vad={mean(silent, 'reacted_vad')} "
              f"(clean {mean(silent, 'clean_reacted_vad')})  onset_in_window_s={mean(silent, 'onset_in_window_s')}")
        print(f"   text tokens in [t0, t1+2s]: overlapped {mean(rs, 'text_in_window')} vs clean {mean(rs, 'clean_text_in_window')}")


if __name__ == "__main__":
    main()
