#!/usr/bin/env python3
"""Design 42b: what the DAgger collection runs did (report only). Per start: how many line tags the beta draw picked and how many were
written (the model silent or on its own tag there) or left (the model speaking a word); on the lines left to the model, how often its own
tag in [line end - 4, line end + 3] was right; after the last line's written tag, how often the model spoke (spoke_words) per arm and
pair kind.

  python -I pace/scripts/ctx42b_collection_stats.py <dir whose subdirs each hold one extracted collection tar (out/)> [--md out.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctx_branch_rollouts import TAGS, spoke_words  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    c, own, post = Counter(), Counter(), Counter()
    for out in sorted(Path(a.root).glob("*/out")):
        for l in (out / "rollouts.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            cdir = out / r["arm"] / str(r["n"])
            tl = json.loads((cdir / "timeline.json").read_text(encoding="utf-8"))
            with np.load(cdir / "prefix.npz") as z:
                st, tk = z["steps"], z["tokens"]
            text = {int(s) - 1: int(row[0]) for s, row in zip(st, tk)}
            segs = {s["name"]: s for s in tl["segments"] if s["kind"] == "play"}
            for t in (tl.get("dagger") or {}).get("tags") or []:
                if t.get("always"):
                    continue
                if t["force"]:
                    c["picked"] += 1
                    c["written" if t.get("applied") else "left (speaking a word)"] += 1
                else:
                    end_f = int(round(segs[t["name"]]["end"] / tl["frame_s"]))
                    got = next((TAGS[text[k]] for k in range(end_f - 4, end_f + 4) if text.get(k) in TAGS), None)
                    own["right" if got == t["want"] else ("wrong" if got else "none")] += 1
            _, sp = spoke_words(st, tk, tl)
            post[(r["arm"], r["tree_pair"], int(sp or 0))] += 1
    L = [f"Line tags picked by the beta draw: {c['picked']}; written {c['written']}, left because the model was speaking a word {c['left (speaking a word)']}.",
         f"Lines left to the model: its own tag right {own['right']}, wrong {own['wrong']}, none {own['none']} "
         f"({100 * own['right'] / max(1, sum(own.values())):.0f}% right).", "",
         "| arm | kind | clips | spoke after the written last-line tag |", "|---|---|---|---|"]
    for arm in ("ctx_me", "ctx_other"):
        for kind in ("own", "note", "handoff"):
            n = post[(arm, kind, 0)] + post[(arm, kind, 1)]
            L.append(f"| {arm} | {kind} | {n} | {post[(arm, kind, 1)]} ({100 * post[(arm, kind, 1)] / max(1, n):.0f}%) |")
    txt = "\n".join(L)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
