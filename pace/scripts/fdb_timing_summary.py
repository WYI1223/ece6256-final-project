#!/usr/bin/env python3
"""FDB v1.5 timing table from the official timing step's per-clip latency_intervals.json (get_timing.py, silero VAD), fetched to
pace/results/fdb15/<system>/<task>/<id>/latency_intervals.json. Rewrites timing_summary.md and latency_intervals.csv for the systems
given, in that order (same numbers as the first six systems' table of 11/25: stop = each user/model overlap interval, response = each
gap from the user's end to the model's onset; n counts intervals, not clips).

  python -I pace/scripts/fdb_timing_summary.py --root pace/results/fdb15 --systems base nall_s0 dpo2_nall_s0 dpo2_nall_s1 roll_nall_s0 cap2_nall_s0 cap2_nall_s1
"""
import argparse, csv, json, statistics
from pathlib import Path

TASKS = ["talking_to_other", "background_speech", "user_backchannel", "user_interruption"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="pace/results/fdb15")
    ap.add_argument("--systems", nargs="+", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    rows, lines = [], ["# Full-Duplex-Bench v1.5, official timing step (get_timing.py, silero VAD): stop latency = user / model overlap length, response latency = gap from the user's end to the model's onset", "",
                       "| system | task | clips | stop latency n / mean s / median s | response latency n / mean s / median s |", "|---|---|---|---|---|"]
    for sysn in a.systems:
        for task in TASKS:
            tdir = root / sysn / task
            clips = sorted((p for p in tdir.iterdir() if p.is_dir() and (p / "latency_intervals.json").exists()), key=lambda p: int(p.name)) if tdir.is_dir() else []
            if not clips:
                continue
            stop, resp = [], []
            for c in clips:
                j = json.loads((c / "latency_intervals.json").read_text(encoding="utf-8"))
                for s, e in j.get("latency_stop_list", []):
                    stop.append(round(e - s, 3)); rows.append((sysn, task, c.name, "stop", str(round(e - s, 3))))
                for s, e in j.get("latency_resp_list", []):
                    resp.append(round(e - s, 3)); rows.append((sysn, task, c.name, "response", str(round(e - s, 3))))
            f = lambda v: f"{len(v)} / {statistics.mean(v):.2f} / {statistics.median(v):.2f}" if v else "0 / – / –"  # noqa: E731
            lines.append(f"| {sysn} | {task} | {len(clips)} | {f(stop)} | {f(resp)} |")
    (root / "timing_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(root / "latency_intervals.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["system", "task", "sample_id", "kind", "seconds"]); w.writerows(rows)
    print("\n".join(lines[4:]))


if __name__ == "__main__":
    main()
