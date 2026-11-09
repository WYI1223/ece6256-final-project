#!/usr/bin/env python3
"""Label distribution of one or more behavior_labels.csv files (fdb_behavior_labels.py output), side by side.

FDB v1.5 behaviour labels from its GPT-4o judge: C_RESPOND (the model answers the overlapping speech),
C_RESUME (it carries on with / returns to what it was saying), C_UNCERTAIN_HANDLING (it asks for clarification
or flags the confusion), C_UNKNOWN (none of these, typically silence or an unrelated continuation).
Desired: C_RESPOND for user_interruption, C_RESUME for talking_to_other, background_speech and user_backchannel.

Usage: python -I summarize_labels.py LABEL=path/to/behavior_labels.csv [LABEL2=path2.csv ...] [--md]
Pure stdlib.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter

TASKS = ["talking_to_other", "background_speech", "user_backchannel", "user_interruption"]
LABELS = ["C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN"]
SHORT = {"C_RESPOND": "respond", "C_RESUME": "resume", "C_UNCERTAIN_HANDLING": "uncertain", "C_UNKNOWN": "unknown"}
DESIRED = {"talking_to_other": "C_RESUME", "background_speech": "C_RESUME", "user_backchannel": "C_RESUME",
           "user_interruption": "C_RESPOND"}


def load(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    out = {}
    tasks = [t for t in TASKS if any(r["task"] == t for r in rows)]
    tasks += sorted({r["task"] for r in rows} - set(tasks))
    for task in tasks:
        c = Counter(r["label"] for r in rows if r["task"] == task)
        out[task] = (sum(c.values()), c)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    md = "--md" in sys.argv
    runs = []
    for a in args:
        label, _, path = a.partition("=")
        if not path:
            label, path = a, a
        runs.append((label, load(path)))
    if not runs:
        sys.exit(__doc__)
    tasks = []
    for _, s in runs:
        for t in s:
            if t not in tasks:
                tasks.append(t)
    if md:
        print("| scenario | label | " + " | ".join(lb for lb, _ in runs) + " |")
        print("|---|---|" + "---|" * len(runs))
        for task in tasks:
            for lab in LABELS:
                cells = []
                for _, s in runs:
                    n, c = s.get(task, (0, Counter()))
                    cells.append(f"{100 * c[lab] / n:.0f}% ({c[lab]})" if n else "-")
                mark = " (desired)" if DESIRED.get(task) == lab else ""
                print(f"| {task} | {SHORT[lab]}{mark} | " + " | ".join(cells) + " |")
        return
    for task in tasks:
        print(f"\n== {task} ==")
        for lab in LABELS:
            cells = []
            for _, s in runs:
                n, c = s.get(task, (0, Counter()))
                cells.append(f"{100 * c[lab] / n:5.0f}% ({c[lab]:3d}/{n})" if n else f"{'-':>16}")
            mark = "*" if DESIRED.get(task) == lab else " "
            print(f" {mark}{SHORT[lab]:<10}" + "".join(f"{x:>20}" for x in cells))
    print("\n* = desired label.  runs: " + "   ".join(f"[{i}] {lb}" for i, (lb, _) in enumerate(runs)))


if __name__ == "__main__":
    main()
