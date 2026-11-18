#!/usr/bin/env python3
"""Tables from the judge labels of the dialogue test (pace/scripts/dialogue_judge.py: behavior.<judge>.<pass>.csv).

Per run and arm, on the clips that pass the validity checks (clip_checks.csv of dialogue_checks.py, column `valid`):
the panel's label per clip = majority over all label files given (every pass of every judge one vote; ties -> the label of
the first file), then counts of RESPOND / CONTINUE / STOP / CLARIFY / OTHER, of the kinds of RESPOND (how) and of
answered_other_person. Agreement: each judge's own majority label per clip, share of clips where the judges agree, Cohen's
kappa on RESPOND vs not; and, with --reference, agreement of the panel with a hand-made label file (arm,n,label).

  python -I pace/scripts/dialogue_labels_summary.py --run NAME=LABEL_DIR,CLIP_CHECKS.csv [...] [--reference NAME=FILE.csv] [--md OUT.md]
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["RESPOND", "CONTINUE", "STOP", "CLARIFY", "OTHER"]
HOWS = ["comply", "decline", "not_for_me", "other"]


def majority(votes):
    c = Counter(votes)
    top = max(c.values())
    for v in votes:                       # ties: the earliest vote among the tied labels
        if c[v] == top:
            return v


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=LABEL_DIR,CLIP_CHECKS.csv")
    ap.add_argument("--reference", action="append", default=[], help="NAME=FILE.csv with arm,n,label (a hand reading)")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    refs = {}
    for r in args.reference:
        name, f = r.split("=", 1)
        refs[name] = {(x["arm"], x["n"]): x["label"] for x in csv.DictReader(open(f, encoding="utf-8"))}
    L = ["# Dialogue test: judge labels", ""]
    for spec in args.run:
        name, rest = spec.split("=", 1)
        ldir, checks = rest.split(",", 1)
        valid = {(r["arm"], r["n"]): r.get("valid") == "1" for r in csv.DictReader(open(checks, encoding="utf-8"))}
        files = sorted(Path(ldir).glob("behavior.*.csv"))
        votes, hows, aop, by_judge = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
        for f in files:
            judge = f.name.split(".")[1]
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if not r.get("label"):
                    continue
                k = (r["arm"], r["n"])
                votes[k].append(r["label"])
                by_judge[judge][k].append(r["label"])
                if r["label"] == "RESPOND":
                    hows[k].append(r.get("how") or "other")
                aop[k].append(r.get("answered_other_person") == "1")
        arms = []
        for k in votes:
            if k[0] not in arms:
                arms.append(k[0])
        judges = sorted(by_judge)
        L += [f"## {name}", "", f"{len(files)} label files ({', '.join(judges)}); clips that pass the validity checks only.", "",
              "| arm | valid clips | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | of RESPOND: comply | decline | not for me | other | took up the other person's answer | unanimous clips |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        panel = {}
        for arm in arms:
            ks = [k for k in votes if k[0] == arm and valid.get(k, False)]
            for k in ks:
                panel[k] = majority(votes[k])
            c = Counter(panel[k] for k in ks)
            hw = Counter(majority(hows[k]) for k in ks if panel[k] == "RESPOND" and hows[k])
            ao = sum(1 for k in ks if sum(aop[k]) * 2 > len(aop[k]))
            un = sum(1 for k in ks if len(set(votes[k])) == 1)
            n = len(ks)
            L.append(f"| {arm} | {n} | {c['RESPOND']} ({100 * c['RESPOND'] / n:.0f}%) | {c['CONTINUE']} | {c['STOP']} | {c['CLARIFY']} | {c['OTHER']} | "
                     f"{hw['comply']} | {hw['decline']} | {hw['not_for_me']} | {hw['other']} | {ao if '+' in arm else '–'} | {un} / {n} |")
        if len(judges) >= 2:
            L += ["", "Agreement between judges (each judge's own majority over its passes; valid clips of all arms):", ""]
            for i in range(len(judges)):
                for j in range(i + 1, len(judges)):
                    ks = [k for k in panel if k in by_judge[judges[i]] and k in by_judge[judges[j]]]
                    a = [majority(by_judge[judges[i]][k]) for k in ks]
                    b = [majority(by_judge[judges[j]][k]) for k in ks]
                    same = sum(x == y for x, y in zip(a, b))
                    L.append(f"- {judges[i]} vs {judges[j]}: same label on {same} / {len(ks)} clips ({100 * same / len(ks):.0f}%); "
                             f"kappa on RESPOND vs not {kappa([x == 'RESPOND' for x in a], [y == 'RESPOND' for y in b]):.2f}")
        if name in refs:
            ks = [k for k in panel if k in refs[name]]
            same = sum(panel[k] == refs[name][k] for k in ks)
            diff = [(k, refs[name][k], panel[k]) for k in ks if panel[k] != refs[name][k]]
            L += ["", f"Against the hand reading: same label on {same} / {len(ks)} clips ({100 * same / len(ks):.0f}%); "
                      f"kappa on RESPOND vs not {kappa([refs[name][k] == 'RESPOND' for k in ks], [panel[k] == 'RESPOND' for k in ks]):.2f}."]
            if diff:
                L.append("Differences (arm/n: hand -> panel): " + "; ".join(f"{k[0]}/{k[1]}: {h} -> {p}" for k, h, p in diff))
        L.append("")
    text = "\n".join(L)
    print(text)
    if args.md:
        Path(args.md).write_text(text + "\n", encoding="utf-8")
        print("->", args.md)


if __name__ == "__main__":
    main()
