#!/usr/bin/env python3
"""Design 42b: the tags a model samples itself at the end of each line in its own free run (plain runs of ctx_branch_rollouts.py --k 0,
or the prefix of K-branch runs). For every user / other-person line of a clip: the first tag token (me 1019 / other 850 / next_me 1443)
the model sampled in content frames [line end - 4, line end + 3] (the line end = the frame after the line's last audio frame in the
timeline; free-run tags land mostly at offset 0 to -3 because the protocol's lines keep a longer quiet tail than the -30 dB trim of the
tree samples), or none. Content frame c = the text token returned at step c + 1. Reports, per item key class, the share
of lines with the correct state tag (synth/scripts/make_state_tags.py's rule: L3_0, L3_1, L6_2 -> next_me, other items keep the
script's tag), and the "announcement step" of 42b's dev gate: the L3 leaves' announcement line (L3_0*) followed by next_me.

  python -I pace/scripts/ctx42b_tag_steps.py <out dir of a run (rollouts.jsonl, <arm>/<n>/prefix.npz, timeline*.json)> [--md out.md]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

TAGS = {1019: "me", 850: "other", 1443: "next_me"}
NEXT_ME = ("L3_0", "L3_1", "L6_2")


def state_tag(item: dict) -> str:
    k = item["name"].rstrip("f")
    return "next_me" if k in NEXT_ME else (item.get("tag") or "other")


def first_tag(steps, tokens, f0: int, f1: int):
    for s, row in zip(steps, tokens):
        c = int(s) - 1
        if f0 <= c <= f1 and int(row[0]) in TAGS:
            return TAGS[int(row[0])]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    root = Path(a.out)
    rows = [json.loads(l) for l in (root / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, per, ann = set(), Counter(), Counter()
    for r in rows:
        key = (r["arm"], str(r["n"]))
        if key in seen:
            continue
        seen.add(key)
        cdir = root / r["arm"] / str(r["n"])
        sj = json.loads((cdir / "script.json").read_text(encoding="utf-8"))
        tl = json.loads((cdir / ("timeline.json" if (cdir / "timeline.json").exists() else "timeline_0.json")).read_text(encoding="utf-8"))
        with np.load(cdir / "prefix.npz") as z:
            st, tk = z["steps"], z["tokens"]
        fs = tl["frame_s"]
        seg = {s["name"]: s for s in tl["segments"] if s["kind"] == "play"}
        for it in sj["items"]:
            s = seg.get(it["name"])
            if s is None:
                continue
            end_f = int(round(s["end"] / fs))
            got = first_tag(st, tk, end_f - 4, end_f + 3)
            want = state_tag(it)
            cls = it["name"].split("_")[0] if not it["name"].startswith("p_") else ("p_0" if it["name"] == "p_0" else "p_mention")
            per[(cls, want, "correct" if got == want else ("none" if got is None else "wrong"))] += 1
            if it["name"].rstrip("f") == "L3_0":
                ann["correct" if got == "next_me" else ("none" if got is None else "wrong")] += 1
    L = ["| line class | state tag wanted | correct | wrong tag | no tag |", "|---|---|---|---|---|"]
    for cls, want in sorted({(c, w) for c, w, _ in per}):
        n = sum(per[(cls, want, x)] for x in ("correct", "wrong", "none"))
        L.append(f"| {cls} | {want} | {per[(cls, want, 'correct')]} / {n} | {per[(cls, want, 'wrong')]} | {per[(cls, want, 'none')]} |")
    n_ann = sum(ann.values())
    L += ["", f"**Announcement step** (L3 leaves, next_me sampled within [-4, +3] frames of the announcement line's end): {ann['correct']} / {n_ann}"
          f" ({100 * ann['correct'] / max(1, n_ann):.0f}%); wrong tag {ann['wrong']}, no tag {ann['none']}."]
    txt = "\n".join(L)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
