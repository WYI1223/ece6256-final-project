#!/usr/bin/env python3
"""Per-clip readings of the decision token, copied out of the runs' timeline.json files into one csv in the repository, so that
paper/make_tables.py can compute the decision-times-execution decomposition without the raw runs.

  python -I pace/scripts/export_tag_readings.py --runs_root F:/Learn/ece6256finalproject/runs_dialogue_listen \
      --out pace/results/dialogue/tag_readings.csv

One row per event clip of every run named moshi_dlg_v1_default_tag_lora_<adapter> under --runs_root: the adapter, the arm, the
script number, and the token readings the runner wrote (probability of the "for me" / "not for me" token at the frame of the
line's end, and their peaks within three frames of it)."""
import argparse
import csv
import json
from pathlib import Path

ARMS = ["int", "st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far"]
PREFIX = "moshi_dlg_v1_default_tag_lora_"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for run in sorted(Path(args.runs_root).iterdir()):
        if not run.name.startswith(PREFIX) or not (run / "raw").is_dir():
            continue
        adapter = run.name[len(PREFIX):]
        for arm in ARMS:
            for d in sorted((run / "raw" / arm).iterdir(), key=lambda p: int(p.name)) if (run / "raw" / arm).is_dir() else []:
                f = d / "timeline.json"
                if not f.exists():
                    continue
                t = json.loads(f.read_text(encoding="utf-8")).get("tag")
                if not t:
                    continue
                rows.append({"adapter": adapter, "arm": arm, "n": d.name,
                             "p_me_end": t.get("p_me_end+0"), "p_other_end": t.get("p_other_end+0"),
                             "max_p_me": t.get("max_p_me"), "max_p_other": t.get("max_p_other"),
                             "sampled_me": int(bool(t.get("sampled_me_steps"))), "sampled_other": int(bool(t.get("sampled_other_steps")))})
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows,", len({r["adapter"] for r in rows}), "adapters ->", args.out)


if __name__ == "__main__":
    main()
