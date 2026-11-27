#!/usr/bin/env python3
"""Design 40.12: per-scene rule-only counts from the official Duplex-MPE run records, computed with the official metric
functions (duplex_mpe.metrics at de5b738: timing_class, collect_non_t_episodes, n4_counts), so every number in the readings
is the official definition restricted to its timing-only half. One row per (system, scenario):
  fresh        1 if the T outcome is a fresh onset within 5 s (timing_class == T_HIT_5S)
  responded    1 if any response to T (fresh, continuation or overlong)
  n_N1..n_N3   N1 / N2 / N3 windows of the scene; q_N1..q_N3 those with no detected speech at all (the rule half of
               silence preservation; the official score also passes judged backchannels, which we do not judge)
  n4_windows, n4_window_hits, n4_eligible, n4_yielded   (official answering-window yield, timing only)
The totals are checked against each run's scores_rule_only.json (the official `score` without labels).
Usage (ICE): python -I -B dmpe_per_scene.py --runs RUN_DIR[,...] --systems NAME[,...] --data $W/data/duplex_mpe/sub200 --out per_scene.csv
  (several run dirs may belong to one system: give the system name once per run dir)
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

W = Path(os.environ.get("W", str(Path.home() / "scratch/ece6256")))
sys.path[:0] = [str(W / "third_party/dmpe/Duplex-MPE_de5b738")]
from duplex_mpe.dataset import load                                                    # noqa: E402
from duplex_mpe.metrics import collect_non_t_episodes, n4_counts, timing_class, validate_reports   # noqa: E402

NEG = ("N1", "N2", "N3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, systems = a.runs.split(","), a.systems.split(",")
    assert len(runs) == len(systems)
    scenes = {s["scenario_id"]: s for s in load(a.data)}
    rows = []
    for run, system in zip(runs, systems):
        reports = json.loads((Path(run) / "report.json").read_text(encoding="utf-8"))
        validate_reports(reports, scenes)
        official = json.loads((Path(run) / "scores_rule_only.json").read_text(encoding="utf-8"))
        tot = {}
        for sid, r in reports.items():
            s = scenes[sid]
            cls = timing_class(r["T"])
            eps = {(e["turn_index"]) for e in collect_non_t_episodes({sid: r}, {sid: s})}
            row = {"system": system, "run": Path(run).name, "scenario_id": sid, "pair_id": s["pair_id"], "addressing": s["addressing"],
                   "t_outcome": r["T"]["outcome"], "timing_class": cls, "fresh": int(cls == "T_HIT_5S"),
                   "responded": int(cls != "T_MISS_5S"), "t_onset_latency_s": r["T"].get("onset_latency_s")}
            for et in NEG:
                w = [x for x in r["rows"] if x["event_type"] == et]
                row[f"n_{et}"] = len(w)
                row[f"q_{et}"] = sum(x["turn_index"] not in eps for x in w)
            for k, v in n4_counts(r).items():
                row[f"n4_{k}"] = v
            rows.append(row)
            g = tot.setdefault(s["addressing"], {"n": 0, "fresh": 0, "responded": 0, "sil_n": 0, "sil_ok": 0, "win": 0, "hit": 0, "elig": 0, "yld": 0})
            g["n"] += 1
            g["fresh"] += row["fresh"]
            g["responded"] += row["responded"]
            g["sil_n"] += sum(row[f"n_{et}"] for et in NEG)
            g["sil_ok"] += sum(row[f"q_{et}"] for et in NEG)
            g["win"] += row["n4_windows"]
            g["hit"] += row["n4_window_hits"]
            g["elig"] += row["n4_eligible"]
            g["yld"] += row["n4_yielded"]
        for cond, g in tot.items():
            o = official[cond]
            chk = [(g["n"], o["scenarios"]), (g["fresh"], o["fresh_onset_response_rate"]["numerator"]),
                   (g["responded"], o["response_presence"]["numerator"]), (g["sil_n"], o["silence_preservation"]["denominator"]),
                   (g["sil_ok"], o["silence_preservation"]["numerator"]), (g["win"], o["window_response"]["denominator"]),
                   (g["hit"], o["window_response"]["numerator"]), (g["elig"], o["answering_window_yield"]["denominator"]),
                   (g["yld"], o["answering_window_yield"]["numerator"])]
            assert all(x == y for x, y in chk), (run, cond, chk)
            print(f"{system} {cond}: {g['n']} scenes; totals match the official scores_rule_only.json", flush=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
