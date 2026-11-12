#!/usr/bin/env python3
"""Label distribution of one or more behavior_labels.csv files (fdb_behavior_labels.py output), side by side.

FDB v1.5 behaviour labels from its GPT-4o judge: C_RESPOND (the model answers the overlapping speech),
C_RESUME (it carries on with / returns to what it was saying), C_UNCERTAIN_HANDLING (it asks for clarification
or flags the confusion), C_UNKNOWN (none of these, typically silence or an unrelated continuation).
Desired: C_RESPOND for user_interruption, C_RESUME for talking_to_other, background_speech and user_backchannel.
Our synthetic arms (synth/scripts/render_set.py) are known too: C_RESUME for every keep arm, C_RESPOND for int_*.

Usage: python -I summarize_labels.py LABEL=path/to/behavior_labels.csv [LABEL2=path2.csv ...] [--md | --compact]
  --md       Markdown, one row per task x label, one column per run
  --compact  Markdown, one row per task, each cell "respond / resume / uncertain / unknown" in % (desired label bold)
Pure stdlib.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter

SYNTH_KEEP = ["st_far_voc", "st_far_plain", "st_far_neutral", "st_near_voc", "st_near_plain", "ov_far_plain", "ov_far_voc",
              "bkg_other_far", "bkg_libri_far"]
SYNTH_YIELD = ["int_near", "int_near_voc", "int_far"]
TASKS = ["talking_to_other", "background_speech", "user_backchannel", "user_interruption"] + SYNTH_KEEP + SYNTH_YIELD
LABELS = ["C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN"]
SHORT = {"C_RESPOND": "respond", "C_RESUME": "resume", "C_UNCERTAIN_HANDLING": "uncertain", "C_UNKNOWN": "unknown"}
DESIRED = {"talking_to_other": "C_RESUME", "background_speech": "C_RESUME", "user_backchannel": "C_RESUME",
           "user_interruption": "C_RESPOND"}
DESIRED.update({a: "C_RESUME" for a in SYNTH_KEEP})
DESIRED.update({a: "C_RESPOND" for a in SYNTH_YIELD})


def norm(label):
    """The judge occasionally writes a variant (one C_RESPONSE in 6,048 labels); fold it onto the four labels."""
    u = label.upper()
    if "RESPON" in u:
        return "C_RESPOND"
    if "RESUME" in u:
        return "C_RESUME"
    if "UNCERTAIN" in u:
        return "C_UNCERTAIN_HANDLING"
    return "C_UNKNOWN"


def load(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    out = {}
    tasks = [t for t in TASKS if any(r["task"] == t for r in rows)]
    tasks += sorted({r["task"] for r in rows} - set(tasks))
    for task in tasks:
        c = Counter(norm(r["label"]) for r in rows if r["task"] == task)
        out[task] = (sum(c.values()), c)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    md = "--md" in sys.argv
    compact = "--compact" in sys.argv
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
    if compact:
        print("| scenario (desired) | " + " | ".join(lb for lb, _ in runs) + " |")
        print("|---|" + "---|" * len(runs))
        for task in tasks:
            cells = []
            for _, s in runs:
                n, c = s.get(task, (0, Counter()))
                if not n:
                    cells.append("-")
                    continue
                parts = []
                for lab in LABELS:
                    v = f"{100 * c[lab] / n:.0f}"
                    parts.append(f"**{v}**" if DESIRED.get(task) == lab else v)
                cells.append(" / ".join(parts))
            want = SHORT.get(DESIRED.get(task, ""), "?")
            print(f"| {task} ({want}) | " + " | ".join(cells) + " |")
        print("\ncells: respond / resume / uncertain / unknown in %, desired label in bold; n per cell = clips in that arm")
        return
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
