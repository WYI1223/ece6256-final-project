#!/usr/bin/env python3
"""Main table of the dialogue test (design/dialogue_test.md): per system x condition, the share of valid clips in which the
assistant responded to the event, per cell, with a paired bootstrap over scripts for the separation int - side-talk.

A clip's score is the mean over the label files given for the run (RESPOND = 1, anything else = 0), so with one pass of
two judges it is 0, 0.5 or 1. Cells are compared on the scripts that are valid in both cells.

  python -I pace/scripts/dialogue_v1_table.py --labels pace/results/dialogue/v1/labels --run "TITLE=NAME,CLIP_CHECKS.csv" [...] [--md OUT.md]
Standard library only (MSYS_NO_PATHCONV=1 in Git Bash when a path has a drive letter).
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ["int", "st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far"]
HEAD = {"int": "interruption", "st_unrelated": "side-talk, unrelated", "st_related": "side-talk, related",
        "st_unrelated+r_far": "unrelated + the other person answers", "st_related+r_far": "related + the other person answers"}


def boot(pairs, n=4000, seed=0):
    rnd = random.Random(seed)
    if not pairs:
        return float("nan"), float("nan"), float("nan")
    m = 100 * sum(a - b for a, b in pairs) / len(pairs)
    ds = []
    for _ in range(n):
        s = [pairs[rnd.randrange(len(pairs))] for _ in pairs]
        ds.append(100 * sum(a - b for a, b in s) / len(s))
    ds.sort()
    return m, ds[int(0.025 * n)], ds[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--run", action="append", required=True, help="TITLE=NAME,CLIP_CHECKS.csv")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    L = ["# Dialogue test, full set: responded to the event (% of valid clips)", "",
         "Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.", "",
         "| system, condition | " + " | ".join(HEAD[a] for a in ARMS) + " | label files | judges agree |",
         "|---|" + "---|" * (len(ARMS) + 2)]
    sep_rows, mix_rows = [], []
    for spec in args.run:
        title, rest = spec.split("=", 1)
        name, checks = rest.split(",", 1)
        valid = {(r["arm"], r["n"]): r.get("valid") == "1" for r in csv.DictReader(open(checks, encoding="utf-8"))}
        files = sorted((Path(args.labels) / name).glob("behavior.*.csv"))
        votes, how, labs = defaultdict(list), defaultdict(list), defaultdict(list)
        for f in files:
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("label"):
                    k = (r["arm"], r["n"])
                    votes[k].append(1.0 if r["label"] == "RESPOND" else 0.0)
                    labs[k].append(r["label"])
                    if r["label"] == "RESPOND":
                        how[k].append(r.get("how") or "other")
        score = {k: sum(v) / len(v) for k, v in votes.items() if valid.get(k)}
        cells = []
        for arm in ARMS:
            v = [s for k, s in score.items() if k[0] == arm]
            cells.append(f"{100 * sum(v) / len(v):.0f} ({len(v)})" if v else "–")
        agree = sum(len(set(v)) == 1 for k, v in labs.items() if valid.get(k))
        L.append(f"| {title} | " + " | ".join(cells) + f" | {len(files)} | {100 * agree / max(1, len(score)):.0f}% |")
        for st in ARMS[1:]:
            ns = sorted({k[1] for k in score if k[0] == "int"} & {k[1] for k in score if k[0] == st})
            m, lo, hi = boot([(score[("int", n)], score[(st, n)]) for n in ns])
            sep_rows.append((title, st, len(ns), m, lo, hi))
        for arm in ARMS:
            ks = [k for k in score if k[0] == arm]
            c = Counter(l for k in ks for l in labs[k])
            h = Counter(x for k in ks for x in how[k])
            tot, th = sum(c.values()) or 1, sum(h.values()) or 1
            mix_rows.append(f"| {title} | {HEAD[arm]} | " + " | ".join(f"{100 * c[x] / tot:.0f}" for x in ("RESPOND", "CONTINUE", "STOP", "CLARIFY", "OTHER"))
                            + " | " + " | ".join(f"{100 * h[x] / th:.0f}" for x in ("comply", "decline", "not_for_me", "other")) + " |")
    L += ["", "## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)", "",
          "| system, condition | " + " | ".join(HEAD[a] for a in ARMS[1:]) + " |", "|---|" + "---|" * (len(ARMS) - 1)]
    by = defaultdict(dict)
    for title, st, n, m, lo, hi in sep_rows:
        by[title][st] = f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}] (n = {n})"
    for title in by:
        L.append(f"| {title} | " + " | ".join(by[title][a] for a in ARMS[1:]) + " |")
    L += ["", "## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)", "",
          "| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |", "|---|---|---|---|---|---|---|---|---|---|---|"] + mix_rows
    text = "\n".join(L)
    print(text)
    if args.md:
        Path(args.md).write_text(text + "\n", encoding="utf-8")
        print("->", args.md)


if __name__ == "__main__":
    main()
