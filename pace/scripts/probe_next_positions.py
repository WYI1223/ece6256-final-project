#!/usr/bin/env python3
"""Design 41.16: from a tag_probe.py csv (--group leaf, three tokens), the per-position reading of the next_me tags: in L3 the first one
follows the announcement line (L3_0) and the second the other person's reading (L3_1); in L6 the one after the hand-over line (L6_2).
Also the last-line tag by leaf. Prints a markdown table.

  python -I pace/scripts/probe_next_positions.py --csv pace/results/dialogue/ctx3f/tag_probe_ctx3f.csv [--md out.md]
"""
import argparse, csv
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        if r["tag_type"] == "line" and r["label"] == "next_me":
            by[(r["list"], r["path"])].append((int(r["frame"]), r["chosen_ok"] == "1", float(r["p_correct"])))
    pos = defaultdict(list)
    names = {("L3", 0): "L3_0 after the announcement line", ("L3", 1): "L3_1 after the other person's reading", ("L6", 0): "L6_2 after the hand-over line"}
    for (leaf, p), v in by.items():
        v.sort()
        for i, (f, ok, pc) in enumerate(v):
            pos[(leaf, i)].append((ok, pc))
    L = [f"# next_me tags by position and the last-line tag by leaf ({a.csv})", "", "| where | n | chosen correctly | mean p(next_me) |", "|---|---|---|---|"]
    for k in sorted(pos):
        v = pos[k]; L.append(f"| {names.get(k, k)} | {len(v)} | {100 * sum(o for o, _ in v) / len(v):.0f}% | {sum(pc for _, pc in v) / len(v):.3f} |")
    ev = defaultdict(list)
    for r in rows:
        if r["tag_type"] == "event":
            ev[r["list"]].append((r["chosen_ok"] == "1", float(r["p_correct"])))
    L += ["", "| leaf | last-line tags | chosen correctly | mean p(correct) |", "|---|---|---|---|"]
    for leaf in sorted(ev):
        v = ev[leaf]; L.append(f"| {leaf} | {len(v)} | {100 * sum(o for o, _ in v) / len(v):.0f}% | {sum(pc for _, pc in v) / len(v):.3f} |")
    s = "\n".join(L) + "\n"; print(s)
    if a.md:
        open(a.md, "w", encoding="utf-8", newline="\n").write(s)


if __name__ == "__main__":
    main()
