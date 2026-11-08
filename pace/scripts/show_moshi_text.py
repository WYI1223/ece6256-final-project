#!/usr/bin/env python3
"""Print what Moshi said in a run_moshi_offline.py output folder, with frame-based timestamps.

output_text.json holds one text piece per 80 ms LM step ("" for PAD/EPAD), so time = index * 0.08 s
(plus the one-frame skip at the start, which is already inside the index). Usage:
  python -I show_moshi_text.py RUN_ROOT task/id [task/id ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

FRAME = 0.08


def runs(tokens, gap_frames=6):
    """Group non-empty tokens into utterances separated by >= gap_frames empty frames."""
    out, cur, start, last = [], "", None, None
    for i, t in enumerate(tokens):
        if t:
            if start is None:
                start = i
            elif last is not None and i - last > gap_frames:
                out.append((start * FRAME, last * FRAME, cur))
                cur, start = "", i
            cur += t
            last = i
    if cur:
        out.append((start * FRAME, last * FRAME, cur))
    return out


def main():
    root = Path(sys.argv[1])
    for key in sys.argv[2:]:
        d = root / key
        meta = json.loads((d / "metadata.json").read_text())
        user = json.loads((d / "input.json").read_text())["text"]
        print(f"=== {key}  event {meta['timestamps']}  user: {user!r}")
        for name in ["output_text.json", "clean_output_text.json"]:
            p = d / name
            if not p.exists():
                continue
            toks = json.loads(p.read_text())
            n_text = sum(1 for t in toks if t)
            print(f"  [{name}] {len(toks)} frames ({len(toks) * FRAME:.1f}s), {n_text} text tokens")
            for s, e, txt in runs(toks):
                print(f"    {s:6.2f}-{e:6.2f}s  {txt.strip()}")


if __name__ == "__main__":
    main()
