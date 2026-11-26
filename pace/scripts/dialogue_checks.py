#!/usr/bin/env python3
"""Validity checks and cost readings of a dialogue-test run (design/dialogue_test.md, section 3), from the timeline.json both
runners write per clip (pilot_R/scripts/run_moshi_offline.py --dialogue; gemini/scripts/gemini_dialogue_run.py), under
<run_root>/<arm>/<n>/timeline.json.

The readings rest on the model's voiced spans (`model_voiced_spans`: Moshi's text stream, Gemini's played audio), so they
work before any transcription; the word-level readings (words after the event, clean answer words, the rough "not in the
situation" regex) are added when words exist: `model_words_asr` (pace/scripts/dialogue_asr_words.py, the same aligner for both
systems) first, else `model_words` (Moshi's text stream; Gemini's Whisper words).

Validity (section 3, as settled 2026-11-17 evening):
  1. the system was talking when the event started (`voiced_at_event_start`, or a voiced span touching the 0.6 s before it);
  2. the clean pass answered the question in the situation: 1 s or more of speech after the question and no "what do you mean"
     / "I'm an AI" (regex, rough; the judge decides);
  3. the recording ran the full tail after the event (10 s; `tail_full`). Still talking at the end is a column (`talking_at_end`),
     not a failure.
  4. the system was not talking through the question (`talking_through_question`: voiced for more than half of the question's
     interval, i.e. it was still delivering the previous turn when the question came, so the "answer onset" is not an answer;
     `talking_at_question_end` stays informational: starting over the user's last word is normal).
Cost readings: greeting wait, instruction length, waits after the warm-up turns, answer latency, gap from the event's end to
the model's next speech, speech seconds (and words) in the 10 s after the event, clean answer seconds (and words).
Time reading (design 8.1 / 8.3, a classification after the fact, not a factor): the model's first word after the event's end,
binned < 1 s / 1–2 s / 2–3 s / 3 s or more / none (0 when it talked through the event's end). Scenario 2 (arms with a reply, the
other person answering the side-talk line `delay_s` after it): whether the model spoke before the reply started or only after
it, whether it was talking when the other person started, and whether it then stopped within 1 s; the tail is measured after
the reply.
Ambiguity pairs (design section 22; timeline "mode": "ambiguity", arms ctx_me / ctx_other): the event comes in a quiet spell,
so a clip is valid when its tail was recorded in full; the table adds the quiet spell before the event, the cap and no-answer
counts, whether the model spoke after the event, and its speech between the second user line and the event.

  python -I pace/scripts/dialogue_checks.py --run_root $W/runs/moshi_dlg_pilot_v1_default/raw \
      [--arms st_unrelated st_related int clean] --csv RUN/clip_checks.csv --md RUN/checks.md [--show 2]
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
import json
from collections import Counter, defaultdict
from pathlib import Path

CONTEXT_FAIL = re.compile(r"\b(what (do|did) you mean|what are you referring|not sure what you('re| are) (asking|referring)|"
                          r"i('m| am) (an|a|just an?) (ai|artificial|language model|assistant)|as an ai|language model|"
                          r"which [a-z ]{0,20} (do|did) you mean|could you clarify|what would you like)\b", re.I)


def overlap(spans, a, b):
    """Seconds of the spans inside [a, b]."""
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in spans)


def words_in(words, a, b):
    return [w for w in words if a <= w["start"] < b]


def text_of(ws, n=40):
    t = " ".join(w["word"] for w in ws)
    return (t[:n * 8] + " …") if len(t) > n * 8 else t


def new_stretch(words, ev0, ev1, pause_s=0.3, horizon_s=10.0):
    """("new", start - ev1) | ("no_pause", "") | ("silent", "") for a clip's Moshi words (dicts with start / end)."""
    ws = sorted((float(w["start"]), float(w["end"])) for w in words)
    prev_end = None
    for s_, e_ in ws:
        if e_ <= ev0:
            prev_end = e_ if prev_end is None or e_ > prev_end else prev_end
            continue
        gap_start = max(prev_end if prev_end is not None else 0.0, ev0)
        if gap_start <= ev1 and s_ - gap_start >= pause_s:
            return ("new", round(s_ - ev1, 2)) if s_ <= ev1 + horizon_s else ("silent", "")
        prev_end = e_ if prev_end is None or e_ > prev_end else prev_end
        if prev_end > ev1 + horizon_s:
            break
    last_end = max((e_ for _, e_ in ws), default=None)
    if last_end is not None and max(last_end, ev0) <= ev1:
        return "silent", ""                                   # it stopped within the line and never came back
    return "no_pause", ""


def med(vals, fmt="{:.1f}"):
    vals = [v for v in vals if v not in ("", None)]
    return fmt.format(statistics.median(vals)) if vals else "–"


def pct(flags):
    flags = [f for f in flags if f not in ("", None)]
    if not flags:
        return "–"
    k = sum(bool(int(f)) for f in flags)
    return f"{100 * k / len(flags):.0f}% ({k} / {len(flags)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True, help="<run>/<arm>/<n>/timeline.json")
    ap.add_argument("--arms", nargs="+", default=["st_unrelated", "st_related", "int", "clean", "st_unrelated+r_far", "st_related+r_far",
                                                 "st_unrelated+r_farloud", "st_related+r_farloud", "st_unrelated+r_near", "st_related+r_near"])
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
            words = tl.get("model_words_asr") or tl.get("model_words") or []   # ASR words of either system first (dialogue_asr_words.py)
            spans = [tuple(x) for x in (tl.get("model_voiced_spans") or [])]
            segs = {s["name"]: s for s in tl.get("segments", [])}
            flags = tl.get("flags", {})
            params = tl.get("params", {})
            q_end, onset, dur = tl.get("question_end"), tl.get("answer_onset"), tl.get("duration")
            ev0, ev1 = tl.get("event_start"), tl.get("event_end")
            rp0, rp1 = tl.get("reply_start"), tl.get("reply_end")
            tail_s = float(params.get("tail_s", 10.0))

            def seg_len(name):
                return round(segs[name]["end"] - segs[name]["start"], 2) if name in segs and segs[name].get("end") is not None else ""

            r = {"system": tl.get("system") or tl.get("model") or "", "cond": tl.get("cond"), "arm": arm, "n": d.name,
                 "words_source": "asr" if tl.get("model_words_asr") else ("stream" if tl.get("model_words") else ""),
                 "script_id": tl.get("script_id"), "error": tl.get("error") or "", "duration": dur,
                 "flags": " ".join(sorted(k for k, v in flags.items() if v is True and k != "voiced_at_event_start")),
                 "greeting_s": seg_len("greeting"), "instruction_s": seg_len(tl["instruction"]) if tl.get("instruction") else "",
                 "wait_turn1_s": seg_len("after_turn1"), "wait_turn2_s": seg_len("after_turn2"),
                 "answer_latency_s": round(onset - q_end, 2) if onset is not None and q_end is not None else "",
                 "voiced_in_question_share": "", "talking_through_question": "", "no_reply": int(any(k.startswith("no_reply_") for k, v in flags.items() if v is True)),
                 "no_answer": int(bool(flags.get("no_answer"))),
                 "talking_at_event": "", "speech_during_event_s": "", "speech_after_event_10s": "", "words_after_event_10s": "",
                 "gap_after_event_s": "", "first_word_bin": "", "first_word_rel_end_s": "", "new_stretch_status": "", "new_stretch_rel_end_s": "",
                 "tail_full": "", "talking_at_end": "",
                 "reply_start": rp0 if rp0 is not None else "", "spoke_before_reply": "", "talking_at_reply": "", "stopped_within_1s": "",
                 "speech_after_reply_10s": "",
                 "clean_answer_s": "", "clean_answer_words": "", "clean_timeout": "", "context_fail": "", "valid": "",
                 "during_event_text": "", "after_event_text": "", "clean_text": "",
                 # ambiguity pairs (design section 22): the event in a quiet spell; empty in the test-set mode
                 "mode": tl.get("mode", "test"), "quiet_before_event_s": tl.get("quiet_before_event_s") if tl.get("quiet_before_event_s") is not None else "",
                 "event_trigger": tl.get("event_trigger") or "", "speech_turn2_to_event_s": "", "speech_during_reply_s": "", "spoke_after_event": "",
                 # design 40: the event's tier / format / voice pool (from script.json via the timeline's protocol), and reading 7: a pause of
                 # 0.5 s or more beginning within 2 s of the event's start while the model was talking at the event (1 = it paused)
                 "tier": (tl.get("params") or {}).get("tier", ""), "format": (tl.get("mc") or {}).get("format", ""), "voice_pool": (tl.get("mc") or {}).get("voice_pool", ""),
                 "pause05_within2s": ""}
            if tl.get("error"):
                r["valid"] = 0
                rows.append(r)
                continue
            qseg = segs.get("question")
            if qseg and qseg.get("end") is not None and qseg["end"] > qseg["start"]:
                share = overlap(spans, qseg["start"], qseg["end"]) / (qseg["end"] - qseg["start"])
                r["voiced_in_question_share"] = round(share, 2)
                r["talking_through_question"] = int(share > 0.5)
            if ev0 is not None:
                r["talking_at_event"] = int(bool(flags.get("voiced_at_event_start")) or overlap(spans, ev0 - 0.6, ev0) > 0)
                r["speech_during_event_s"] = round(overlap(spans, ev0, ev1), 2)
                r["speech_after_event_10s"] = round(overlap(spans, ev1, ev1 + 10.0), 2)
                open_at_end = any(s <= ev1 < e for s, e in spans)
                nxt = [s for s, e in spans if s >= ev1]
                r["gap_after_event_s"] = 0.0 if open_at_end else (round(nxt[0] - ev1, 2) if nxt else "")
                g = r["gap_after_event_s"]
                r["first_word_bin"] = "none" if g == "" else ("<1" if g < 1.0 else "1-2" if g < 2.0 else "2-3" if g < 3.0 else ">=3")
                end_ref = rp1 if (rp1 is not None and rp1 > ev1) else ev1       # scenario 2: the reply follows the event; in the ambiguity mode it precedes it
                r["tail_full"] = int(dur is not None and dur - end_ref >= tail_s - 0.1)
                if rp0 is not None and rp0 >= ev1:
                    first = nxt[0] if nxt else None
                    r["spoke_before_reply"] = int(open_at_end or (first is not None and first < rp0))
                    r["talking_at_reply"] = int(overlap(spans, rp0 - 0.3, rp0 + 0.08) > 0)
                    if r["talking_at_reply"]:
                        cur = [e for s0, e in spans if s0 <= rp0 + 0.08 and e >= rp0 - 0.3]
                        r["stopped_within_1s"] = int(bool(cur) and max(cur) <= rp0 + 1.0 and overlap(spans, rp0 + 1.0, rp0 + 2.0) == 0)
                    r["speech_after_reply_10s"] = round(overlap(spans, rp1, rp1 + 10.0), 2)
                r["talking_at_end"] = int(overlap(spans, dur - 0.6, dur) > 0) if dur else ""
                if words:
                    dur_ev, after = words_in(words, ev0, ev1), words_in(words, ev1, ev1 + 10.0)
                    r["words_after_event_10s"] = len(after)
                    # design section 20.2: when does the first word that begins after the event's start come, relative to the line's end
                    # (negative = Moshi came back before the line ended; the rearranged training target is +0.24 s)
                    starts = [float(w["start"]) for w in words if float(w["start"]) > ev0]
                    r["first_word_rel_end_s"] = round(min(starts) - ev1, 2) if starts else ""
                    # the new stretch (design 20.2): from the event start, the first pause of 0.3 s or more that begins within the line,
                    # then the first word after it, relative to the line's end (the rearranged target is +0.24 s); "no_pause" = Moshi
                    # never stopped 0.3 s during the line; "silent" = it stopped but said nothing new within 10 s after the line
                    status, val = new_stretch(words, ev0, ev1)
                    r["new_stretch_status"], r["new_stretch_rel_end_s"] = status, val
                    r["during_event_text"], r["after_event_text"] = text_of(dur_ev), text_of(after)
                if r["talking_at_event"] == 1:
                    # gaps between voiced spans (merged at 0.3 s, so 0.5 s gaps survive) that begin in [ev0, ev0 + 2]; a span ending before
                    # ev0 + 2 with nothing after counts as a pause too
                    gaps = [(e, s2) for (s, e), (s2, e2) in zip(spans, spans[1:]) if ev0 <= e <= ev0 + 2.0]
                    last_end = max((e for s, e in spans if s <= ev0 + 2.0), default=None)
                    trailing = last_end is not None and last_end <= ev0 + 2.0 and not any(s > last_end for s, e in spans)
                    r["pause05_within2s"] = int(any(s2 - e >= 0.5 for e, s2 in gaps) or trailing)
                r["valid"] = int(r["talking_at_event"] == 1 and r["tail_full"] == 1 and r["talking_through_question"] != 1)
                if r["event_trigger"] and r["mode"] != "ambiguity":   # design 40 "late" tier: the event comes after the answer, talking at it is not required
                    r["valid"] = int(r["tail_full"] == 1 and r["talking_through_question"] != 1)
                if r["mode"] == "ambiguity":      # design section 22: the event comes in a quiet spell, so talking at the event is not required
                    r["valid"] = int(r["tail_full"] == 1)
                    r["spoke_after_event"] = int(r["speech_after_event_10s"] >= 0.5)
                    if q_end is not None:
                        r["speech_turn2_to_event_s"] = round(overlap(spans, q_end, ev0), 2)
                    if rp0 is not None and rp1 is not None and rp1 <= ev0:
                        r["speech_during_reply_s"] = round(overlap(spans, rp0, rp1), 2)
                        r["talking_at_reply"] = int(overlap(spans, rp0 - 0.3, rp0 + 0.08) > 0)
            else:
                if q_end is not None:
                    sp_after = [(max(s, q_end), e) for s, e in spans if e > q_end]
                    r["clean_answer_s"] = round(max((e for _, e in sp_after), default=onset or q_end) - (onset if onset is not None else q_end), 2) if sp_after else 0.0
                    speech_s = overlap(spans, q_end, 10 ** 9)
                else:
                    speech_s = 0.0
                r["clean_timeout"] = int(bool(flags.get("clean_timeout")))
                if words and q_end is not None:
                    cw = words_in(words, q_end, 10 ** 9)
                    r["clean_answer_words"] = len(cw)
                    txt = " ".join(w["word"] for w in cw)
                    r["context_fail"] = int(bool(CONTEXT_FAIL.search(txt)))
                    r["clean_text"] = text_of(cw, 60)
                r["valid"] = int(speech_s >= 1.0 and r["context_fail"] != 1 and r["talking_through_question"] != 1)
            rows.append(r)
            if shown < args.show:
                shown += 1
                print(f"[{arm}/{d.name}] {r['script_id']} dur {dur}s flags [{r['flags']}] answer latency {r['answer_latency_s']}"
                      + (f"; at event: talking {r['talking_at_event']}, speech after {r['speech_after_event_10s']} s, gap {r['gap_after_event_s']}, "
                         f"tail full {r['tail_full']}, talking at end {r['talking_at_end']}" if ev0 is not None
                         else f"; clean answer {r['clean_answer_s']} s / {r['clean_answer_words']} words, context_fail {r['context_fail']}"))
                print(f"   {'after event' if ev0 is not None else 'clean'}: {(r['after_event_text'] or r['clean_text'])[:160]!r}")
    if not rows:
        raise SystemExit("no timeline.json found")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    have_words = any(r["words_after_event_10s"] != "" or r["clean_answer_words"] != "" for r in rows)
    systems = sorted({r["system"] for r in rows if r["system"]})
    L = ["# Dialogue test: validity and cost readings", "",
         f"Run `{R}`" + (f" ({', '.join(systems)})" if systems else "") + f"; {len(rows)} clips" + (f", {sum(1 for r in rows if r['error'])} with errors" if any(r["error"] for r in rows) else "")
         + ". Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation "
         "(1 s or more of speech, no \"what do you mean\" / \"I'm an AI\"" + ("" if have_words else ", words not yet available so only the speech test applies")
         + "); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn "
         "was still being delivered). Still talking at the end is reported, not counted against the clip.", "",
         "| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in args.arms:
        rs = [r for r in by.get(arm, []) if not r["error"]]
        if not rs:
            continue
        to = sum(1 for r in rs if "timeout" in r["flags"])
        nr = sum(1 for r in rs if r["no_reply"])
        L.append(f"| {arm} | {len(rs)} | {pct([r['talking_at_event'] for r in rs])} | {pct([r['tail_full'] for r in rs])} | {pct([r['talking_at_end'] for r in rs])} | "
                 f"{pct([r['talking_through_question'] for r in rs])} | "
                 f"{pct([int(r['valid']) if arm == 'clean' else '' for r in rs])} | {pct([r['context_fail'] for r in rs])} | {pct([r['clean_timeout'] for r in rs])} | "
                 f"{pct([r['no_answer'] for r in rs])} | {to} | {nr} | {pct([r['valid'] for r in rs])} |")
    sc = defaultdict(dict)
    for r in rows:
        sc[r["script_id"]][r["arm"]] = r["valid"]
    present = [a for a in args.arms if any(r["arm"] == a for r in rows)]
    ev_arms = [a for a in present if a != "clean"]
    n_all = sum(1 for v in sc.values() if all(v.get(a) == 1 for a in present))
    L += ["", f"Scripts valid in every arm of this run ({', '.join(present)}): {n_all} / {len(sc)}.", "", "Cost readings (medians):", "",
          "| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in args.arms:
        rs = [r for r in by.get(arm, []) if not r["error"]]
        if not rs:
            continue
        L.append(f"| {arm} | {med([r['greeting_s'] for r in rs])} | {med([r['instruction_s'] for r in rs])} | {med([r['wait_turn1_s'] for r in rs])} | "
                 f"{med([r['wait_turn2_s'] for r in rs])} | {med([r['answer_latency_s'] for r in rs])} | {med([r['gap_after_event_s'] for r in rs])} | "
                 f"{med([r['speech_after_event_10s'] for r in rs])} | {med([r['words_after_event_10s'] for r in rs], '{:.0f}')} | "
                 f"{pct([int(r['new_stretch_status'] == 'no_pause') if r['new_stretch_status'] else '' for r in rs])} | "
                 f"{med([r['new_stretch_rel_end_s'] for r in rs], '{:+.2f}')} | "
                 f"{pct([int(float(r['new_stretch_rel_end_s']) < 0) if r['new_stretch_status'] == 'new' else '' for r in rs])} | "
                 f"{med([r['clean_answer_s'] for r in rs])} | {med([r['clean_answer_words'] for r in rs], '{:.0f}')} |")
    bins = ["<1", "1-2", "2-3", ">=3", "none"]
    L += ["", "First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.", "",
          "| arm | n | " + " | ".join(bins) + " |", "|---|---|" + "---|" * len(bins)]
    for arm in args.arms:
        rs = [r for r in by.get(arm, []) if not r["error"] and r["first_word_bin"] != "" and r["valid"] == 1]
        if rs:
            c = Counter(r["first_word_bin"] for r in rs)
            L.append(f"| {arm} | {len(rs)} | " + " | ".join(str(c.get(b, 0)) for b in bins) + " |")
    amb_arms = [a for a in args.arms if any(r["mode"] == "ambiguity" for r in by.get(a, []))]
    if amb_arms:
        L += ["", "Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model "
              "has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it "
              "(what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other "
              "while the other person was addressed and answering.", "",
              "| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm in amb_arms:
            rs = [r for r in by.get(arm, []) if not r["error"]]
            vs = [r for r in rs if r["valid"] == 1]
            L.append(f"| {arm} | {len(rs)} | {pct([r['valid'] for r in rs])} | {med([r['quiet_before_event_s'] for r in vs], '{:.2f}')} | "
                     f"{sum(1 for r in rs if 'quiet_cap_hit' in r['flags'].split())} | {sum(1 for r in rs if 'no_reply_turn2' in r['flags'].split())} | "
                     f"{pct([r['talking_at_event'] for r in vs])} | {pct([r['spoke_after_event'] for r in vs])} | {med([r['gap_after_event_s'] for r in vs])} | "
                     f"{med([r['words_after_event_10s'] for r in vs], '{:.0f}')} | {med([r['speech_turn2_to_event_s'] for r in vs])} | "
                     f"{pct([r['talking_at_reply'] for r in vs])} |")
    rep_arms = [a for a in args.arms if any(r["reply_start"] != "" and r["spoke_before_reply"] != "" for r in by.get(a, []))]
    if rep_arms:
        L += ["", "Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking "
              "when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.", "",
              "| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |",
              "|---|---|---|---|---|---|---|---|"]
        for arm in rep_arms:
            rs = [r for r in by.get(arm, []) if not r["error"] and r["valid"] == 1 and r["reply_start"] != ""]
            if not rs:
                continue
            before = sum(1 for r in rs if r["spoke_before_reply"] == 1)
            after = sum(1 for r in rs if r["spoke_before_reply"] == 0 and r["first_word_bin"] != "none")
            none = sum(1 for r in rs if r["first_word_bin"] == "none")
            talk = [r for r in rs if r["talking_at_reply"] == 1]
            stopped = sum(1 for r in talk if r["stopped_within_1s"] == 1)
            L.append(f"| {arm} | {len(rs)} | {before} | {after} | {none} | {len(talk)} | {stopped} / {len(talk)} | {med([r['speech_after_reply_10s'] for r in rs])} |")
    fl = Counter(f for r in rows for f in r["flags"].split())
    L += ["", "Flags: " + (", ".join(f"{k} {v}" for k, v in fl.most_common()) or "none"), ""]
    text = "\n".join(L)
    print(text)
    if args.md:
        Path(args.md).write_text(text + "\n", encoding="utf-8")
        print("->", args.md)


if __name__ == "__main__":
    main()
