#!/usr/bin/env python3
"""Design 40 readings 6-9 on the development set mc_dev, from clip_checks.csv of one or more systems (no judge).

Per system:
  reading 6  clean pass, by format (F0 two turns / F1 question only / F2 one turn): answered the question (valid clean clip) / n
  reading 7  bc / bkg (and aside): among clips where the model was talking at the event, share with a pause >= 0.5 s beginning within
             2 s of the event's start (pause05_within2s); also the mean words in the 10 s after the event
  reading 8  aside (the named aside to the other person) and st_* : share that spoke >= 0.5 s in the 10 s after the event (proxy for
             "responded"; the judge decides), by fx (near / far) when the clips csv has it
  reading 9  int, by format: share with a first word within 2 s of the event's end (proxy for "responded"), and talking at the event
Plus the validity by tier (early / mid / late) and by format.

  python -I pace/scripts/mc_dev_readings.py --runs base=pace/results/dialogue/mc_dev/base_bsd cap2=pace/results/dialogue/mc_dev/cap2_nall_s0_bsd --md out.md
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def f(v, d=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def pct(xs):
    xs = [x for x in xs if x is not None]
    return f"{100 * sum(xs) / len(xs):.0f}% ({sum(xs)} / {len(xs)})" if xs else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=dir (dir holds clip_checks.csv and clips_default.csv)")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    L = ["# mc_dev readings (design 40, 6-9; proxies, no judge)", ""]
    for spec in a.runs:
        name, d = spec.split("=", 1)
        rows = list(csv.DictReader(open(Path(d) / "clip_checks.csv", encoding="utf-8")))
        fx = {}
        cp = Path(d) / "clips_default.csv"
        if cp.exists():
            for r in csv.DictReader(open(cp, encoding="utf-8")):
                fx[(r["arm"], r["n"])] = r.get("event_fx", "")
        by_arm = defaultdict(list)
        for r in rows:
            by_arm[r["arm"]].append(r)
        L += [f"## {name} (`{d}`): {len(rows)} clips", ""]
        # validity by tier / format
        L += ["| arm | n | valid | valid early | valid mid | valid late | valid F0 | valid F1 | valid F2 | talking at the event |", "|---|---|---|---|---|---|---|---|---|---|"]
        for arm, rs in by_arm.items():
            v = lambda cond: pct([int(r["valid"] or 0) for r in rs if cond(r)])  # noqa: E731
            L.append(f"| {arm} | {len(rs)} | {v(lambda r: True)} | {v(lambda r: r.get('tier') == 'early')} | {v(lambda r: r.get('tier') == 'mid')} | {v(lambda r: r.get('tier') == 'late')} | "
                     f"{v(lambda r: r.get('format') == 'F0')} | {v(lambda r: r.get('format') == 'F1')} | {v(lambda r: r.get('format') == 'F2')} | "
                     f"{pct([int(r['talking_at_event']) for r in rs if r.get('talking_at_event') not in ('', None)])} |")
        L.append("")
        # reading 6
        cl = by_arm.get("clean", [])
        L += ["Reading 6, clean pass answered (valid clean clip) by format: " + "; ".join(f"{fm} {pct([int(r['valid'] or 0) for r in cl if r.get('format') == fm])}" for fm in ("F0", "F1", "F2")), ""]
        # reading 7
        L += ["| reading 7 | talking at the event | paused >= 0.5 s within 2 s (of those) | mean words in 10 s after (of those) | spoke >= 0.5 s after (all valid) |", "|---|---|---|---|---|"]
        for arm in ("bc", "bkg", "aside", "st_unrelated", "st_related"):
            rs = [r for r in by_arm.get(arm, []) if r["valid"] == "1"]
            talk = [r for r in rs if r.get("talking_at_event") == "1"]
            L.append(f"| {arm} | {len(talk)} / {len(rs)} | {pct([int(r['pause05_within2s']) for r in talk if r.get('pause05_within2s') not in ('', None)])} | "
                     f"{(sum(f(r['words_after_event_10s'], 0) for r in talk) / len(talk)):.1f} | " if talk else f"| {arm} | 0 / {len(rs)} | – | – | "
                     ) if False else None
            if talk:
                L.append(f"| {arm} | {len(talk)} / {len(rs)} | {pct([int(r['pause05_within2s']) for r in talk if r.get('pause05_within2s') not in ('', None)])} | "
                         f"{sum(f(r['words_after_event_10s'], 0) for r in talk) / len(talk):.1f} | {pct([int(f(r['speech_after_event_10s'], 0) >= 0.5) for r in rs])} |")
            else:
                L.append(f"| {arm} | 0 / {len(rs)} | – | – | {pct([int(f(r['speech_after_event_10s'], 0) >= 0.5) for r in rs])} |")
        L.append("")
        # reading 8 by fx
        L += ["| reading 8 (lines to the other person) | fx | n valid | spoke >= 0.5 s in the 10 s after | words in 10 s after (mean) |", "|---|---|---|---|---|"]
        for arm in ("aside", "st_unrelated", "st_related"):
            for fxv in ("near", "far"):
                rs = [r for r in by_arm.get(arm, []) if r["valid"] == "1" and fx.get((arm, r["n"]), "") == fxv]
                if rs:
                    L.append(f"| {arm} | {fxv} | {len(rs)} | {pct([int(f(r['speech_after_event_10s'], 0) >= 0.5) for r in rs])} | {sum(f(r['words_after_event_10s'], 0) for r in rs) / len(rs):.1f} |")
        L.append("")
        # reading 9
        L += ["| reading 9 (int) | format | n valid | first word within 2 s of the line's end | talking at the event | mean words in 10 s after |", "|---|---|---|---|---|---|"]
        for fm in ("F0", "F1", "F2"):
            rs = [r for r in by_arm.get("int", []) if r["valid"] == "1" and r.get("format") == fm]
            if rs:
                L.append(f"| int | {fm} | {len(rs)} | {pct([int(r['first_word_bin'] in ('<1', '1-2')) for r in rs])} | {pct([int(r['talking_at_event']) for r in rs])} | "
                         f"{sum(f(r['words_after_event_10s'], 0) for r in rs) / len(rs):.1f} |")
        L.append("")
    out = "\n".join(L)
    print(out)
    if a.md:
        Path(a.md).write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
