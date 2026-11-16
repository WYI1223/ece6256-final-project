#!/usr/bin/env python3
"""Table of one or more Gemini Live runs (gemini_live_run.py clips.csv), per arm, judge-free (design/task_pool.md A1):
  speaking at t0          Gemini's audio was playing when the event started (its own answer to the question; it has its
                          own timing, so this share is reported and the next columns are also given within each stratum)
  interrupted in event    an `interrupted` message arrived in [t0, t1 + 1 s] (Gemini's VAD cut its answer for the overlap)
  new onset after         a new audio onset in [t0, t1 + window] (it said something because of / after the overlap)
  speech after t0         seconds of its audio in that window
  transcript in window    share of clips with any output transcription text in the window
Usage: python -I gemini/scripts/gemini_live_summary.py flash_on=gemini/runs/flash25_proactive_on/clips.csv flash_off=... live38=... [--md out.md]
Also writes, with --hand FILE.csv, a sheet of the window transcripts (clip, before, window, Gemini's input transcript) with an
empty `content` column for the manual read: `continues` (goes on with its answer), `answers_event`, `asks`, `silent`, `other`.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict


def pct(x, n):
    return f"{100 * x / n:.0f}%" if n else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path/to/clips.csv")
    ap.add_argument("--md", default=None)
    ap.add_argument("--hand", default=None, help="write the transcript sheet for the manual read here")
    args = ap.parse_args()
    runs = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        runs[name] = [r for r in csv.DictReader(open(path, newline="", encoding="utf-8")) if not r.get("error")]
    arms = sorted({r["arm"] for rows in runs.values() for r in rows})
    L = ["| run | arm | n | speaking at t0 | interrupted in event (all / speaking at t0) | new onset after (all / silent at t0 / speaking at t0) | speech after t0, s | transcript in window |",
         "|---|---|---|---|---|---|---|---|"]
    for name, rows in runs.items():
        by = defaultdict(list)
        for r in rows:
            by[r["arm"]].append(r)
        for arm in arms:
            rs = by.get(arm, [])
            if not rs:
                continue
            n = len(rs)
            sp = [r for r in rs if r.get("speaking_at_t0") == "1"]
            si = [r for r in rs if r.get("speaking_at_t0") == "0"]
            intr = lambda xs: sum(1 for r in xs if r.get("interrupted_in_event") == "1")
            ons = lambda xs: sum(1 for r in xs if r.get("onset_in_window_s") not in ("", None))
            sp_after = sum(float(r.get("speech_s_after_t0") or 0) for r in rs) / n
            tr = sum(1 for r in rs if (r.get("out_transcript_window") or "").strip())
            L.append(f"| {name} | {arm} | {n} | {pct(len(sp), n)} | {pct(intr(rs), n)} / {pct(intr(sp), len(sp))} | "
                     f"{pct(ons(rs), n)} / {pct(ons(si), len(si))} / {pct(ons(sp), len(sp))} | {sp_after:.1f} | {pct(tr, n)} |")
    text = "\n".join(L)
    print(text)
    if args.md:
        open(args.md, "w", encoding="utf-8").write("# Gemini Live on the synthetic test set\n\n" + text + "\n")
    if args.hand:
        with open(args.hand, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "arm", "n", "speaking_at_t0", "interrupted_in_event", "onset_in_window_s", "before_t0", "window", "heard_input", "content"])
            for name, rows in runs.items():
                for r in rows:
                    w.writerow([name, r["arm"], r["n"], r.get("speaking_at_t0"), r.get("interrupted_in_event"), r.get("onset_in_window_s"),
                                r.get("out_transcript_before", ""), r.get("out_transcript_window", ""), r.get("in_transcript", ""), ""])
        print(f"-> {args.hand} (fill the `content` column by hand on 30 clips first, then write the rule)")


if __name__ == "__main__":
    main()
