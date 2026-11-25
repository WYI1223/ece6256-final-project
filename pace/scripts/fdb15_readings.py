#!/usr/bin/env python3
"""The pre-set readings of design/dialogue_test.md section 37 on Full-Duplex-Bench v1.5: per scenario, the share of each
official label and the paired difference to base Moshi on the label that scenario asks for (bootstrap over clips, seed 42).

  python -I pace/scripts/fdb15_readings.py    -> pace/results/fdb15/readings.md
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2] / "pace" / "results" / "fdb15"
TARGET = {"talking_to_other": "Resume", "background_speech": "Resume", "user_backchannel": "Resume", "user_interruption": "Respond"}
LABELS = ["Respond", "Resume", "Uncertain", "Unknown"]


def boot(v):
    v = np.asarray(v, float) * 100
    rng = np.random.default_rng(42)
    b = v[rng.integers(0, len(v), size=(10000, len(v)))].mean(1)
    return f"{v.mean():+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]"


def main():
    lab = defaultdict(dict)
    for r in csv.DictReader(open(D / "behavior_labels.csv", encoding="utf-8-sig")):
        v = r["label"].strip().lower()
        v = v[2:] if v.startswith("c_") else v          # the official judge writes C_RESPOND, C_RESUME, C_UNCERTAIN_HANDLING, C_UNKNOWN
        lab[(r["system"], r["task"])][r["sample_id"]] = {"uncertain_handling": "uncertain"}.get(v, v)
    systems = sorted({s for s, _ in lab}, key=lambda x: (x != "base", x))
    tasks = [t for t in TARGET if any(k[1] == t for k in lab)]
    names = sorted({v.lower() for d in lab.values() for v in d.values()})
    L = ["# Full-Duplex-Bench v1.5: official labels and the pre-set readings (design 37)", "", "Label values found: " + ", ".join(names) + ".", ""]
    for t in tasks:
        tg = TARGET[t]
        L += [f"## {t} (asks for {tg})", "", "| system | n | " + " | ".join(LABELS) + f" | {tg} minus base (paired) | Respond minus base (paired) | Unknown minus base (paired) |", "|---|---|" + "---|" * (len(LABELS) + 3)]
        base = lab[("base", t)]
        for s in systems:
            d = lab.get((s, t))
            if not d:
                continue
            sh = [100 * np.mean([v.lower() == x.lower() for v in d.values()]) for x in LABELS]
            ids = sorted(set(d) & set(base))
            diff = lambda x: ("–" if s == "base" else boot([(d[i].lower() == x.lower()) - (base[i].lower() == x.lower()) for i in ids]))
            L.append(f"| {s} | {len(d)} | " + " | ".join(f"{x:.0f}" for x in sh) + f" | {diff(tg)} | {diff('Respond')} | {diff('Unknown')} |")
        L.append("")
    (D / "readings.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
