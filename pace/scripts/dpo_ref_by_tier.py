#!/usr/bin/env python3
"""Design 40.9 check: a reference table (dpo_ref.json of a lora_dialogue.sbatch reference pass: "<preferred>|<rejected>" -> [lp_pos, lp_neg])
regrouped by the pairs' event tier (the pair lists' "tier": early / mid / late). Prints a markdown table per (table, lists) argument.

  python -I pace/scripts/dpo_ref_by_tier.py --name "mc_keep, listen_tag_nall_s0" --table dpo_ref_mc_keep_s0.json --lists train_mc_keep_bsd.jsonl train_mc_keep_libri.jsonl
"""
import argparse, json, statistics
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--lists", nargs="+", required=True)
    a = ap.parse_args()
    table = json.load(open(a.table, encoding="utf-8"))
    g, miss = defaultdict(list), 0
    for p in a.lists:
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l); key = r["path"] + "|" + r["neg"][0]
            if key not in table:
                miss += 1; continue
            lp, ln = table[key]; g[r.get("tier") or "?"].append(lp - ln)
    allv = [x for v in g.values() for x in v]
    print(f"\n**{a.name}**: {len(allv)} pairs matched, {miss} not in the table\n")
    print("| tier | n | mean lp_pos - lp_neg | median | share preferred > 0 |\n|---|---|---|---|---|")
    for t in ("early", "mid", "late", "?"):
        v = g.get(t)
        if v:
            print(f"| {t} | {len(v)} | {statistics.mean(v):+.1f} | {statistics.median(v):+.1f} | {sum(x > 0 for x in v) / len(v):.3f} |")
    print(f"| all | {len(allv)} | {statistics.mean(allv):+.1f} | {statistics.median(allv):+.1f} | {sum(x > 0 for x in allv) / len(allv):.3f} |")


if __name__ == "__main__":
    main()
