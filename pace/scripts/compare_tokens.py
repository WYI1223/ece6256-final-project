#!/usr/bin/env python3
"""Determinism check of the dialogue runner: compare two runs of the same clips step by step. With tokens.npz on both sides,
the text token and Moshi's eight audio codebooks (columns 0..8 of `tokens`, rows aligned on `frame`); otherwise
output_text.json (Moshi's text piece per step, the same clock), plus the timeline's answer onset and event start. Used in
design section 17 B to confirm the hidden-state tap (a copy inside the CUDA graph) left the generation unchanged against run
7156312 (which predates tokens.npz, so it is compared on output_text.json).

  python -I pace/scripts/compare_tokens.py <run_a_root> <run_b_root> [--arms int ...] [--ids 1 2 ...]
<run_root>/<arm>/<n>/{tokens.npz | output_text.json, timeline.json} on both sides.
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--arms", nargs="+", default=["int"])
ap.add_argument("--ids", nargs="*", default=None)
args = ap.parse_args()
A, B = Path(args.a), Path(args.b)
same_all, n_clips = True, 0


def steps(root: Path):
    """{frame_or_step: tuple} and the kind of comparison."""
    if (root / "tokens.npz").exists():
        import numpy as np
        z = np.load(root / "tokens.npz")
        return dict(zip(z["frame"].tolist(), map(tuple, z["tokens"][:, :9].tolist()))), "tokens"
    t = json.loads((root / "output_text.json").read_text(encoding="utf-8"))
    return {i: (p,) for i, p in enumerate(t)}, "text"


for arm in args.arms:
    ids = args.ids or sorted((p.name for p in (B / arm).iterdir() if p.is_dir()), key=lambda s: int(s) if s.isdigit() else s)
    for n in ids:
        da, db = A / arm / n, B / arm / n
        if not da.exists() or not db.exists():
            print(f"{arm}/{n}: missing {'A' if not da.exists() else 'B'}")
            same_all = False
            continue
        (ta, ka), (tb, kb) = steps(da), steps(db)
        if ka != kb:   # one side has only the text: compare texts
            ta, _ = steps.__wrapped__(da) if False else ({i: (p,) for i, p in enumerate(json.loads((da / "output_text.json").read_text(encoding="utf-8")))}, "text")
            tb, _ = ({i: (p,) for i, p in enumerate(json.loads((db / "output_text.json").read_text(encoding="utf-8")))}, "text")
            ka = "text"
        common = sorted(set(ta) & set(tb))
        eq = [ta[f] == tb[f] for f in common]
        first_diff = next((f for f, e in zip(common, eq) if not e), None)
        tla = json.loads((da / "timeline.json").read_text(encoding="utf-8")) if (da / "timeline.json").exists() else {}
        tlb = json.loads((db / "timeline.json").read_text(encoding="utf-8")) if (db / "timeline.json").exists() else {}
        tl_same = all(tla.get(k) == tlb.get(k) for k in ("answer_onset", "event_start", "event_end", "duration"))
        n_clips += 1
        same = first_diff is None and len(ta) == len(tb) and tl_same
        same_all &= same
        print(f"{arm}/{n} ({ka}): A {len(ta)} steps, B {len(tb)} steps, {len(common)} common, equal {sum(eq) / max(1, len(eq)) * 100:.1f}%"
              + (f", first difference at step {first_diff} ({first_diff * 0.08:.2f} s)" if first_diff is not None else ", identical")
              + f"; timeline answer_onset {tla.get('answer_onset')} vs {tlb.get('answer_onset')}, event_start {tla.get('event_start')} vs {tlb.get('event_start')}")
print(f"SUMMARY: {n_clips} clips, {'all identical step by step' if same_all else 'differences found'}")
sys.exit(0 if same_all else 1)
