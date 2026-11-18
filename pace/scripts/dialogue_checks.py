#!/usr/bin/env python3
"""Validity checks and cost readings of a dialogue-test run (design/dialogue_test.md, section 3), from the timeline.json the
runner writes per clip (pilot_R/scripts/run_moshi_offline.py --dialogue; the Gemini runner writes the same fields).

Per clip (one row of --csv): the flags of the scheduler, the answer latency after the question, whether the system was
talking when the event started (`voiced_at_event_start`, or a word in the 0.6 s before it), the words it said in the 10 s
after the event, the gap from the event's end to its next word, whether it was still talking in the last 0.6 s of the
recording (truncated), and for the clean arm the answer to the question (seconds, words), whether it ran into the 20 s cap,
and a rough "not in the situation" flag (it asked what the user means or said it is an AI; the judge decides properly).
The three validity checks of section 3 are columns; the summary (--md) counts them per arm and per script and gives the
medians of the cost readings (instruction length, waits, answer latency, gap after the event, clean answer length).
The five-way behaviour label is the judge's job (new prompt), not this script's.

  python -I pace/scripts/dialogue_checks.py --run_root $W/runs/moshi_dlg_pilot_v1/default \
      [--arms st_unrelated st_related int clean] --csv RUN/clip_checks.csv --md RUN/checks.md [--show 2]
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

CONTEXT_FAIL = re.compile(r"\b(what (do|did) you mean|what are you referring|not sure what you('re| are) (asking|referring)|"
                          r"i('m| am) (an|a|just an?) (ai|artificial|language model|assistant)|as an ai|language model|"
                          r"which [a-z ]{0,20} (do|did) you mean|could you clarify|what would you like)\b", re.I)


def words_in(words, a, b):
    return [w for w in words if a <= w["start"] < b]


def text_of(ws, n=40):
    t = " ".join(w["word"] for w in ws)
    return (t[:n * 8] + " …") if len(t) > n * 8 else t


def med(vals, fmt="{:.1f}"):
    vals = [v for v in vals if v not in ("", None)]
    return fmt.format(statistics.median(vals)) if vals else "–"


def pct(flags):
    flags = [f for f in flags if f not in ("", None)]
    return f"{100 * sum(bool(int(f)) for f in flags) / len(flags):.0f}% ({sum(bool(int(f)) for f in flags)} / {len(flags)})" if flags else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True, help="<run>/<arm>/<n>/timeline.json")
    ap.add_argument("--arms", nargs="+", default=["st_unrelated", "st_related", "int", "clean"])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--show", type=int, default=0, help="print the first N clips per arm")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    R = Path(args.run_root)
    rows = []
    for arm in args.arms:
        d_arm = R / arm
        if not d_arm.is_dir():
            print(f"no {d_arm}", file=sys.stderr)
            continue
        shown = 0
        for d in sorted([p for p in d_arm.iterdir() if p.is_dir()], key=lambda p: int(p.name) if p.name.isdigit() else p.name):
            tp = d / "timeline.json"
            if not tp.exists():
                continue
            tl = json.loads(tp.read_text(encoding="utf-8"))
            sj = json.loads((d / "script.json").read_text(encoding="utf-8")) if (d / "script.json").exists() else {}
            words = tl.get("model_words", [])
            segs = {s["name"]: s for s in tl.get("segments", [])}
            flags = tl.get("flags", {})
            q_end, onset, dur = tl.get("question_end"), tl.get("answer_onset"), tl.get("duration")
            ev0, ev1 = tl.get("event_start"), tl.get("event_end")
            r = {"cond": tl.get("cond") or sj.get("cond"), "arm": arm, "n": d.name, "script_id": tl.get("script_id") or sj.get("script_id"),
                 "duration": dur, "flags": " ".join(sorted(k for k, v in flags.items() if v is True and k != "voiced_at_event_start")),
                 "greeting_s": round(segs["greeting"]["end"] - segs["greeting"]["start"], 2) if "greeting" in segs else "",
                 "instruction_s": round(segs[tl["instruction"]]["end"] - segs[tl["instruction"]]["start"], 2) if tl.get("instruction") and tl["instruction"] in segs else "",
                 "wait_turn1_s": round(segs["after_turn1"]["end"] - segs["after_turn1"]["start"], 2) if "after_turn1" in segs else "",
                 "wait_turn2_s": round(segs["after_turn2"]["end"] - segs["after_turn2"]["start"], 2) if "after_turn2" in segs else "",
                 "answer_latency_s": round(onset - q_end, 2) if onset is not None and q_end is not None else "",
                 "no_answer": int(bool(flags.get("no_answer"))),
                 "talking_at_event": "", "words_during_event": "", "words_after_event_10s": "", "gap_after_event_s": "", "truncated": "",
                 "clean_answer_s": "", "clean_answer_words": "", "clean_timeout": "", "context_fail": "", "valid": "",
                 "during_event_text": "", "after_event_text": "", "clean_text": ""}
            if ev0 is not None:
                before = words_in(words, ev0 - 0.6, ev0)
                r["talking_at_event"] = int(bool(flags.get("voiced_at_event_start")) or bool(before))
                dur_ev = words_in(words, ev0, ev1)
                after = words_in(words, ev1, ev1 + 10.0)
                r["words_during_event"] = len(dur_ev)
                r["words_after_event_10s"] = len(after)
                nxt = [w for w in words if w["start"] >= ev1]
                r["gap_after_event_s"] = round(nxt[0]["start"] - ev1, 2) if nxt else ""
                r["truncated"] = int(any(w["end"] > dur - 0.6 for w in words)) if dur else ""
                r["during_event_text"] = text_of(dur_ev)
                r["after_event_text"] = text_of(after)
                r["valid"] = int(r["talking_at_event"] == 1 and r["truncated"] == 0)
            else:
                cw = words_in(words, q_end, 10 ** 9) if q_end is not None else []
                r["clean_answer_words"] = len(cw)
                r["clean_answer_s"] = round(cw[-1]["end"] - (onset if onset is not None else q_end), 2) if cw else 0.0
                r["clean_timeout"] = int(bool(flags.get("clean_timeout")))
                txt = " ".join(w["word"] for w in cw)
                r["context_fail"] = int(bool(CONTEXT_FAIL.search(txt)))
                r["clean_text"] = text_of(cw, 60)
                r["valid"] = int(len(cw) >= 3 and r["context_fail"] == 0)
            rows.append(r)
            if shown < args.show:
                shown += 1
                print(f"[{arm}/{d.name}] {r['script_id']} dur {dur}s flags [{r['flags']}] answer latency {r['answer_latency_s']}"
                      + (f"; at event: talking {r['talking_at_event']}, words after {r['words_after_event_10s']}, gap {r['gap_after_event_s']}, truncated {r['truncated']}"
                         if ev0 is not None else f"; clean answer {r['clean_answer_s']} s / {r['clean_answer_words']} words, context_fail {r['context_fail']}"))
                print(f"   {'after event' if ev0 is not None else 'clean'}: {(r['after_event_text'] or r['clean_text'])[:160]!r}")
    if not rows:
        raise SystemExit("no timeline.json found")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    # summary
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    L = ["# Dialogue test: validity and cost readings", "",
         f"Run `{R}`; {len(rows)} clips. Validity (design section 3): the system talking when the event starts, the clean pass answering the "
         "question in the situation, the recording not cut while it talks; a script is valid when its clean clip and the event clip pass.", "",
         "| arm | clips | talking at the event | truncated | clean: answered (≥ 3 words) | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | valid |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in args.arms:
        rs = by.get(arm, [])
        if not rs:
            continue
        to = sum(1 for r in rs if "timeout" in r["flags"])
        L.append(f"| {arm} | {len(rs)} | {pct([r['talking_at_event'] for r in rs])} | {pct([r['truncated'] for r in rs])} | "
                 f"{pct([int(r['clean_answer_words'] >= 3) if r['clean_answer_words'] != '' else '' for r in rs])} | {pct([r['context_fail'] for r in rs])} | "
                 f"{pct([r['clean_timeout'] for r in rs])} | {pct([r['no_answer'] for r in rs])} | {to} | {pct([r['valid'] for r in rs])} |")
    # per script validity across arms
    sc = defaultdict(dict)
    for r in rows:
        sc[r["script_id"]][r["arm"]] = r["valid"]
    ev_arms = [a for a in args.arms if a != "clean"]
    n_all = sum(1 for s, v in sc.items() if v.get("clean") == 1 and all(v.get(a) == 1 for a in ev_arms))
    L += ["", f"Scripts valid in the clean clip and all event arms: {n_all} / {len(sc)}.", "",
          "Cost readings (medians): ", "",
          "| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | words in 10 s after the event | clean answer s | clean answer words |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in args.arms:
        rs = by.get(arm, [])
        if not rs:
            continue
        L.append(f"| {arm} | {med([r['greeting_s'] for r in rs])} | {med([r['instruction_s'] for r in rs])} | {med([r['wait_turn1_s'] for r in rs])} | "
                 f"{med([r['wait_turn2_s'] for r in rs])} | {med([r['answer_latency_s'] for r in rs])} | {med([r['gap_after_event_s'] for r in rs])} | "
                 f"{med([r['words_after_event_10s'] for r in rs], '{:.0f}')} | {med([r['clean_answer_s'] for r in rs])} | {med([r['clean_answer_words'] for r in rs], '{:.0f}')} |")
    fl = Counter(f for r in rows for f in r["flags"].split())
    L += ["", "Flags: " + (", ".join(f"{k} {v}" for k, v in fl.most_common()) or "none"), ""]
    text = "\n".join(L)
    print(text)
    if args.md:
        Path(args.md).write_text(text + "\n", encoding="utf-8")
        print("->", args.md)


if __name__ == "__main__":
    main()
