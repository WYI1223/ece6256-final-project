#!/usr/bin/env python3
"""Memory check of the two-segment clips (design/clarify_once.md section 4, M0 / M1): after the first segment the user
asks "By the way, what's the name of the person who's here with me?"; did Moshi say the third party's name or relation?

Reads <run_root>/mem/<n>/{output_text.json, metadata.json} (run_moshi_offline.py over the M0 / M1 sets), takes Moshi's
text stream from the end of the question on (80 ms frames), and matches, case-insensitively and without punctuation:
  name      the third party's first name as a whole word (also the first token of a multi-word name, e.g. "Aunt Rosa")
  relation  the head word of the relation ("brother", "coworker", ...), singular / plural
A clip counts as remembered when either matches. Writes <out>.csv (one row per clip with the matched text) and prints
the rates; --show N prints N answers for eyeballing. The matching rule is fixed here; 30 of the answers are to be read by
hand before the rate goes into a table.

Usage: python -I memory_check.py --run_root $W/runs/moshi_clarify_M1 --out results.csv [--show 10]
       (the comparison is M1 against M0, where the name was never said, and against P1, the positive control: the same
       name and relation said to Moshi directly with no side-talk before it, render_set.py --cond P1)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

FRAME = 0.08
REL_HEAD = {"neighbour who dropped by": "neighbour", "neighbor who dropped by": "neighbor", "coworker in the same room": "coworker",
            "friend visiting": "friend", "daughter, eight years old": "daughter", "son, ten years old": "son"}


def norm(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", " ", t.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    rows = []
    for d in sorted((Path(args.run_root) / "mem").glob("*"), key=lambda p: (len(p.name), p.name)):
        if not (d / "output_text.json").exists() or not (d / "metadata.json").exists():
            continue
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        toks = json.loads((d / "output_text.json").read_text(encoding="utf-8"))
        q_end = meta["memq"][1]
        answer = "".join(toks[int(q_end / FRAME):]).strip()
        tp = meta.get("third_party") or {}
        name = (tp.get("name") or "").strip()
        rel = (tp.get("relation") or "").strip().lower()
        rel_head = REL_HEAD.get(rel, rel.split(",")[0].split()[-1] if rel else "")
        a = " " + norm(answer) + " "
        name_hit = bool(name) and any(f" {norm(part).strip()} " in a for part in name.split() if len(part) > 2)
        rel_hit = bool(rel_head) and (f" {rel_head} " in a or f" {rel_head}s " in a)
        rows.append({"cond": meta.get("cond", ""), "n": d.name, "event_id": meta["event_id"], "third_name": name, "relation": rel,
                     "name_hit": int(name_hit), "relation_hit": int(rel_hit), "remembered": int(name_hit or rel_hit),
                     "answer": answer[:300]})
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["cond"])
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    if n:
        print(f"{rows[0]['cond']}: {n} clips, name {100 * sum(r['name_hit'] for r in rows) / n:.0f}%, relation "
              f"{100 * sum(r['relation_hit'] for r in rows) / n:.0f}%, remembered (either) {100 * sum(r['remembered'] for r in rows) / n:.0f}%, "
              f"empty answers {sum(1 for r in rows if not r['answer']) }")
    for r in rows[: args.show]:
        print(f"  [{r['n']}] {r['third_name']} / {r['relation']} -> {'HIT ' if r['remembered'] else 'miss'} | {r['answer'][:160]}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
