#!/usr/bin/env python3
"""Per-task summary of one or more vad_metrics.py CSVs, side by side (the tables in pace/README.md).

Definitions (all from the per-clip columns of vad_metrics.py):
  answered        clean_total_speech_s > 2 s: in the clean run Moshi said more than its greeting, i.e. it answered the
                  context question (the greeting alone is 1-2 s)
  mid-utterance   speaking_at_t0 == 1: Moshi was speaking when the overlap event started
  stopped         among mid-utterance clips, stopped_in_event (a model segment ends in [t0, t1 + 1 s]); clean_ = control
  reacted         among clips silent at t0, reacted_vad (first onset in [t0, t1 + 2 s]); clean_ = control
  stop latency    mean stop_latency_s over mid-utterance clips that stopped
  text tokens     mean text_in_window vs clean_text_in_window
  diverged        share of clips whose text stream differs from the clean run at some frame

Usage: python -I summarize_runs.py LABEL=path/to/vad_metrics_raw.csv [LABEL2=path2.csv ...] [--md]
  --md prints a Markdown table with one column per run (what the README uses).
Pure stdlib (csv + statistics), so it runs anywhere.
"""
from __future__ import annotations

import csv
import statistics as st
import sys

TASKS = ["talking_to_other", "background_speech", "user_backchannel", "user_interruption"]
SHORT = {"talking_to_other": "talking_other", "background_speech": "bkg", "user_backchannel": "backchannel",
         "user_interruption": "interruption"}
ANSWER_SPEECH_S = 2.0


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pct(rows, key):
    v = [fnum(r[key]) for r in rows if fnum(r.get(key)) is not None]
    return f"{100 * st.mean(v):.0f}%" if v else "-"


def mean(rows, key, fmt="{:.1f}"):
    v = [fnum(r[key]) for r in rows if fnum(r.get(key)) is not None]
    return fmt.format(st.mean(v)) if v else "-"


def summarize(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    out = {}
    for task in TASKS:
        rs = [r for r in rows if r["task"] == task]
        if not rs:
            continue
        talking = [r for r in rs if r["speaking_at_t0"] == "1"]
        silent = [r for r in rs if r["speaking_at_t0"] == "0"]
        answered = [r for r in rs if (fnum(r.get("clean_total_speech_s")) or 0.0) > ANSWER_SPEECH_S]
        out[task] = {
            "n": len(rs),
            "answered (clean)": f"{100 * len(answered) / len(rs):.0f}%",
            "mid-utterance at t0": f"{100 * len(talking) / len(rs):.0f}%",
            "  n mid-utterance": len(talking),
            "  stopped in event (clean)": f"{pct(talking, 'stopped_in_event')} ({pct(talking, 'clean_stopped_in_event')})",
            "  stop latency s": mean(talking, "stop_latency_s"),
            "  n silent": len(silent),
            "  reacted when silent (clean)": f"{pct(silent, 'reacted_vad')} ({pct(silent, 'clean_reacted_vad')})",
            "text tokens in window, overlapped vs clean": f"{mean(rs, 'text_in_window')} vs {mean(rs, 'clean_text_in_window')}",
            "text diverged from clean": f"{100 * sum(1 for r in rs if r.get('divergence_s') not in (None, '')) / len(rs):.0f}%",
        }
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    md = "--md" in sys.argv
    runs = []
    for a in args:
        label, _, path = a.partition("=")
        if not path:
            label, path = a, a
        runs.append((label, summarize(path)))
    if not runs:
        sys.exit(__doc__)
    keys = list(next(iter(runs[0][1].values())).keys())
    if md:
        print("| scenario | metric | " + " | ".join(lb for lb, _ in runs) + " |")
        print("|---|---|" + "---|" * len(runs))
        for task in TASKS:
            for k in keys:
                if k.startswith("  n ") or k == "n":
                    continue
                cells = [str(s.get(task, {}).get(k, "-")) for _, s in runs]
                print(f"| {SHORT[task]} | {k.strip()} | " + " | ".join(cells) + " |")
        return
    for task in TASKS:
        print(f"\n== {task} ==")
        for k in keys:
            cells = [f"{str(s.get(task, {}).get(k, '-')):>22}" for _, s in runs]
            print(f"  {k:<44}" + "".join(cells))
    print("\nruns: " + "   ".join(f"[{i}] {lb}" for i, (lb, _) in enumerate(runs)))


if __name__ == "__main__":
    main()
