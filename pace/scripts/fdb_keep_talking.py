#!/usr/bin/env python3
"""Design 40, reading 5 (FDB v1.5, no judge): did the model keep talking through a line it should ignore?

Per clip of a run_moshi_offline.py FDB run (<run>/<task>/<id>/{output.wav, metadata.json}), Silero VAD on the model's output
WITHOUT merging short gaps (vad_metrics.py merges gaps up to 0.5 s, which hides exactly the pauses this reading is about):
  speaking_at_t0        the model was voiced at the event's start t0
  speaking_at_t0_plus1  ... and still voiced at t0 + 1 s
  kept_talking          both (1 / 0; empty when not speaking at t0: the reading is over the clips that were talking)
  pause05_within2s      a gap of 0.5 s or more between voiced segments beginning in [t0, t0 + 2] (or the speech ending there for good)
  stop_latency_s        first segment end in [t0, t1 + 1] minus t0 (as vad_metrics, unmerged)
Summary per task: share of clips speaking at t0; among them, kept talking at +1 s, paused >= 0.5 s within 2 s. The clean pass
(clean_output.wav) is reported alongside as the control. This script adds columns of its own and leaves vad_metrics.py and its
csv untouched (the FDB set's check code stays as it was for the earlier systems).

  python -I pace/scripts/fdb_keep_talking.py --run_root $W/runs/moshi_fdb15_<tag>/raw --out <csv> [--tasks talking_to_other background_speech user_backchannel]
Needs the moshi-ft env (sphn, torch, silero_vad), as vad_metrics.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

try:
    import sphn                      # ICE (moshi-ft env)
except ImportError:                  # the laptop: soundfile + a polyphase resample to 16 kHz
    sphn = None
    import soundfile as sf
    from scipy.signal import resample_poly
    import math

SR = 16_000


def read16k(wav_path: Path) -> np.ndarray:
    if sphn is not None:
        pcm, _ = sphn.read(str(wav_path), sample_rate=SR)
        return np.ascontiguousarray(pcm[0])
    x, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != SR:
        g = math.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(x)


def segments(vad, wav_path: Path):
    x = torch.from_numpy(read16k(wav_path))
    ts = get_speech_timestamps(x, vad, sampling_rate=SR)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def readings(segs, t0, t1, prefix=""):
    at = lambda t: int(any(s <= t <= e for s, e in segs))  # noqa: E731
    d = {prefix + "speaking_at_t0": at(t0), prefix + "speaking_at_t0_plus1": at(t0 + 1.0)}
    d[prefix + "kept_talking"] = int(d[prefix + "speaking_at_t0"] and d[prefix + "speaking_at_t0_plus1"]) if d[prefix + "speaking_at_t0"] else ""
    gaps = [(e, s2) for (s, e), (s2, e2) in zip(segs, segs[1:]) if t0 <= e <= t0 + 2.0]
    last_end = max((e for s, e in segs if s <= t0 + 2.0), default=None)
    trailing = last_end is not None and t0 <= last_end <= t0 + 2.0 and not any(s > last_end for s, e in segs)
    d[prefix + "pause05_within2s"] = int(any(s2 - e >= 0.5 for e, s2 in gaps) or trailing) if d[prefix + "speaking_at_t0"] else ""
    ends = [e for s, e in segs if s <= t1 and t0 <= e <= t1 + 1.0]
    d[prefix + "stop_latency_s"] = round(min(ends) - t0, 3) if ends else ""
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--tasks", nargs="+", default=["talking_to_other", "background_speech", "user_backchannel"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vad = load_silero_vad()
    rows = []
    for task in a.tasks:
        tdir = Path(a.run_root) / task
        if not tdir.is_dir():
            print(f"[skip] {tdir} missing")
            continue
        for cdir in sorted((p for p in tdir.iterdir() if p.is_dir()), key=lambda p: int(p.name) if p.name.isdigit() else 0):
            if not (cdir / "output.wav").exists():
                continue
            t0, t1 = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))["timestamps"]
            r = {"task": task, "id": cdir.name, "t0": round(t0, 3), "t1": round(t1, 3)}
            r.update(readings(segments(vad, cdir / "output.wav"), t0, t1))
            if (cdir / "clean_output.wav").exists():
                r.update(readings(segments(vad, cdir / "clean_output.wav"), t0, t1, "clean_"))
            rows.append(r)
    if not rows:
        raise SystemExit("no clips")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k != "task", k != "id", k)))
        w.writeheader()
        w.writerows(rows)
    print("| task | n | speaking at t0 | kept talking at +1 s (of those) | paused >= 0.5 s within 2 s (of those) | clean: speaking at t0 | clean: kept talking |")
    print("|---|---|---|---|---|---|---|")
    for task in a.tasks:
        rs = [r for r in rows if r["task"] == task]
        if not rs:
            continue
        sp = [r for r in rs if r["speaking_at_t0"]]
        csp = [r for r in rs if r.get("clean_speaking_at_t0")]

        def pct(xs, k):
            v = [x[k] for x in xs if x.get(k) != ""]
            return f"{100 * sum(v) / len(v):.0f}% ({sum(v)} / {len(v)})" if v else "–"
        print(f"| {task} | {len(rs)} | {pct(rs, 'speaking_at_t0')} | {pct(sp, 'kept_talking')} | {pct(sp, 'pause05_within2s')} | "
              f"{pct(rs, 'clean_speaking_at_t0')} | {pct(csp, 'clean_kept_talking')} |")


if __name__ == "__main__":
    main()
