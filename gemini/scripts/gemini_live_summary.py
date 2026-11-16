#!/usr/bin/env python3
"""Table of one or more Gemini Live runs (gemini_live_run.py clips.csv), per arm, judge-free (design/task_pool.md A1):
  turn open at t0         Gemini had started a turn (first output transcription or audio) that was not complete when the
                          event started: its own answer to the question, which has its own timing (the 5-clip smoke test:
                          it starts about 2.5 s after the question ends, right where our event lands)
  speaking at t0          its audio was actually playing on the client at t0 (the audio often lags the transcription)
  interrupted in event    an `interrupted` message in [t0, t1 + 1 s] (its VAD cut the turn for the overlap)
  new onset after         a new audio onset in [t0, t1 + window] (a response to the overlap, or the answer resuming)
  response latency        median seconds from the event end to the first audio onset after it (all clips with one)
  transcript in window    share of clips with output transcription text in the window
Usage: python -I gemini/scripts/gemini_live_summary.py flash_on=gemini/runs/flash25_on/clips.csv flash_off=... live38=... [--md out.md] [--hand sheet.csv]
--hand writes a sheet of the window transcripts (before t0, the window, what Gemini heard) with an empty `content` column for
the manual read: `continues` (goes on with its answer to the question), `answers_event`, `asks`, `silent`, `other`.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict


def pct(x, n):
    return f"{100 * x / n:.0f}%" if n else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path/to/clips.csv")
    ap.add_argument("--md", default=None)
    ap.add_argument("--hand", default=None)
    args = ap.parse_args()
    runs = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        runs[name] = [r for r in csv.DictReader(open(path, newline="", encoding="utf-8")) if not r.get("error")]
    arms = sorted({r["arm"] for rows in runs.values() for r in rows})
    L = ["| run | arm | n | turn open at t0 | speaking at t0 | interrupted in event (all / turn open) | new onset after (all / turn open / not) | response latency, s (median) | speech after t0, s | transcript in window |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, rows in runs.items():
        by = defaultdict(list)
        for r in rows:
            by[r["arm"]].append(r)
        for arm in arms:
            rs = by.get(arm, [])
            if not rs:
                continue
            n = len(rs)
            op = [r for r in rs if r.get("turn_open_at_t0") == "1"]
            cl = [r for r in rs if r.get("turn_open_at_t0") == "0"]
            intr = lambda xs: sum(1 for r in xs if r.get("interrupted_in_event") == "1")
            ons = lambda xs: sum(1 for r in xs if (r.get("onset_in_window_s") or "") != "")
            lat = [float(r["response_latency_s"]) for r in rs if (r.get("response_latency_s") or "") != ""]
            sp_after = sum(float(r.get("speech_s_after_t0") or 0) for r in rs) / n
            tr = sum(1 for r in rs if (r.get("out_transcript_window") or "").strip())
            L.append(f"| {name} | {arm} | {n} | {pct(len(op), n)} | {pct(sum(1 for r in rs if r.get('speaking_at_t0') == '1'), n)} | "
                     f"{pct(intr(rs), n)} / {pct(intr(op), len(op))} | {pct(ons(rs), n)} / {pct(ons(op), len(op))} / {pct(ons(cl), len(cl))} | "
                     f"{statistics.median(lat):.1f} (n = {len(lat)}) | {sp_after:.1f} | {pct(tr, n)} |" if lat else
                     f"| {name} | {arm} | {n} | {pct(len(op), n)} | {pct(sum(1 for r in rs if r.get('speaking_at_t0') == '1'), n)} | "
                     f"{pct(intr(rs), n)} / {pct(intr(op), len(op))} | {pct(ons(rs), n)} / {pct(ons(op), len(op))} / {pct(ons(cl), len(cl))} | - | {sp_after:.1f} | {pct(tr, n)} |")
    text = "\n".join(L)
    print(text)
    if args.md:
        open(args.md, "w", encoding="utf-8").write("# Gemini Live on the synthetic test set\n\n" + text + "\n")
    if args.hand:
        with open(args.hand, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "arm", "n", "turn_open_at_t0", "interrupted_in_event", "response_latency_s", "before_t0", "window", "heard_input", "content"])
            for name, rows in runs.items():
                for r in rows:
                    w.writerow([name, r["arm"], r["n"], r.get("turn_open_at_t0"), r.get("interrupted_in_event"), r.get("response_latency_s"),
                                r.get("out_transcript_before", ""), r.get("out_transcript_window", ""), r.get("in_transcript", ""), ""])
        print(f"-> {args.hand} (fill `content` by hand on 30 clips first, then write the rule)")


if __name__ == "__main__":
    main()
