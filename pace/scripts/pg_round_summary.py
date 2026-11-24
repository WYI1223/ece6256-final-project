#!/usr/bin/env python3
"""One row per round of pace/slurm/pg_rounds.sh (design/dialogue_test.md section 30.6: the learning curve): from the round's scores
csv (rollout_score.py), the weighted-sample summaries (rollout_pg_samples.py) and the round's training metrics.

Columns: round, adapter, then per class (int, st, noans): mean_reward, words_free0 (share of rollouts with no word in the 5 s),
tag_me / tag_other / tag_none (int and st), groups, groups_signal (reward not all equal), samples (rollouts that entered the loss);
then from the training metrics (means over the round's steps): pg_loss, pg_text_lp, pg_audio_lp, pg_kl, text_loss_win (the anchor's
window loss), tag_p_correct, steps. Appends to --out (header once) and prints the row; --json prints the dict instead of appending.

  python -I pace/scripts/pg_round_summary.py --round 0 --adapter <dir> --scores r0/rollouts/scores.csv --samples r0/samples \\
      --metrics runs/lora_dlg_pg_v1_r0_s0_<job>/metrics.train.jsonl --out runs/pg_v1/rounds.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rollout_pairs import reward_of, typed  # noqa: E402

RULES = {"int": "(tag_label == 'me') + (words_window > 0)", "st": "(tag_label == 'other') + (new_stretch_status == 'new')", "noans": "(words_window > 0)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--samples", default=None, help="dir with pg_<cls>_summary.json (optional)")
    ap.add_argument("--metrics", default=None, help="metrics.train.jsonl of the round's training (optional)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.scores, encoding="utf-8")))
    row = {"round": args.round, "adapter": args.adapter}
    for cls in ("int", "st", "noans"):
        rs = [r for r in rows if r["cls"] == cls]
        if not rs:
            continue
        rew = [reward_of(RULES[cls], typed(r)) for r in rs]
        groups = defaultdict(list)
        for r, w in zip(rs, rew):
            groups[r["id"]].append(w)
        row[f"{cls}_mean_reward"] = round(statistics.mean(rew), 3)
        row[f"{cls}_words_free0"] = round(sum(1 for r in rs if int(r["words_free"]) == 0) / len(rs), 3)
        if cls != "noans":
            for lab in ("me", "other", "none"):
                row[f"{cls}_tag_{lab}"] = round(sum(1 for r in rs if r["tag_label"] == lab) / len(rs), 3)
        row[f"{cls}_groups"] = len(groups)
        row[f"{cls}_groups_signal"] = sum(1 for g in groups.values() if len(set(g)) > 1)
        n_samples = ""
        if args.samples:
            sp = Path(args.samples) / f"pg_{cls}_summary.json"
            if sp.exists():
                n_samples = json.loads(sp.read_text(encoding="utf-8"))["stats"].get("samples written", 0)
        row[f"{cls}_samples"] = n_samples
    if args.metrics and Path(args.metrics).exists():
        ms = [json.loads(l) for l in open(args.metrics, encoding="utf-8") if l.strip()]
        for k in ("pg_loss", "pg_text_lp", "pg_audio_lp", "pg_kl", "text_loss_win", "tag_p_correct"):
            v = [m[k] for m in ms if k in m and m[k] == m[k]]
            row[k] = round(statistics.mean(v), 4) if v else ""
        row["steps"] = ms[-1].get("step", len(ms)) if ms else ""
    if args.json:
        print(json.dumps(row))
        return
    if args.out:
        out = Path(args.out)
        new = not out.exists()
        with open(out, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
