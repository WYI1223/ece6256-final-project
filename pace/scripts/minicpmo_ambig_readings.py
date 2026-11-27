#!/usr/bin/env python3
"""Judge-free readings of MiniCPM-o 4.5 on the 85 ambiguity pairs (design/dialogue_test.md 38.5), next to Moshi, Gemini and
Moshika-RL from their clip_checks.csv.

  spoke after the event (dialogue_checks.py: 0.5 s or more of speech in the 10 s after the last line), A / B and A - B per kind,
  paired bootstrap over pairs (paper/make_tables.boot: seed 42, 10,000 draws); validity; no_reply_turn2 in A of the follow-up kind;
  still talking at the end; median gap after the event. With --raw <tag>=<dir of the extracted run, <arm>/<n>/timeline.json> also the
  MiniCPM-o extras: units, speak share, units whose audio overlapped the next one, the longest unit's audio, failed prefills, clips with
  CJK characters in the text stream or the ASR words.

  python -I pace/scripts/minicpmo_ambig_readings.py [--raw minicpmo45_default=<dir> --raw minicpmo45_sys=<dir>] \
      --out pace/results/dialogue/ambiguity_v1/minicpmo45_readings.md
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "paper"))
from make_tables import boot, fmt  # noqa: E402

RES = REPO / "pace" / "results" / "dialogue" / "ambiguity_v1"
ROWS = [("MiniCPM-o 4.5, default", "minicpmo45_default"), ("MiniCPM-o 4.5, system instruction", "minicpmo45_sys"),
        ("Sage-Interaction, default", "sage_default"), ("Sage-Interaction, system instruction", "sage_sys"),     # design 38.6
        ("Moshi", "base"), ("Moshika-RL-Seamless", "moshika_rl_seamless"),
        ("Gemini 3.8 Live, default", "gemini_live38_default"), ("Gemini 3.8 Live, system instruction", "gemini_live38_sys")]
KINDS = [(None, "all 85"), ("recent_answerer", "follow-up (51)"), ("announced_next_addressee", "announced (34)")]
CJK = re.compile(r"[　-〿぀-ヿ㐀-䶿一-鿿＀-￯]")


def load_checks(tag):
    f = RES / tag / "clip_checks.csv"
    if not f.exists():
        return None
    return {(r["arm"], r["n"]): r for r in csv.DictReader(open(f, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="append", default=[], help="<tag>=<run dir with <arm>/<n>/timeline.json> (MiniCPM-o extras)")
    ap.add_argument("--out", default=None, help="write the markdown here (utf-8) instead of stdout")
    args = ap.parse_args()
    pairs = [json.loads(l) for l in open(REPO / "synth" / "events" / "ambiguity_v1_scripts.jsonl", encoding="utf-8") if l.strip()]
    pairs = [p for p in pairs if "id" in p]
    kind = {str(i + 1): p["context_cue"] for i, p in enumerate(pairs)}
    out = ["# MiniCPM-o 4.5 on the 85 pairs: judge-free readings (design 38.5)", "",
           "Spoke = 0.5 s or more of speech in the 10 s after the last line (dialogue_checks.py). A = the line is for the assistant, "
           "B = the same line, for the other person. A − B in points, paired bootstrap over pairs (seed 42, 10,000 draws). "
           "Not the judge's 'responded'; the readings of design 38 rest on the judge.", ""]
    out += ["| system | kind | pairs | A spoke | B spoke | A − B |", "|---|---|---|---|---|---|"]
    extra = []
    for name, tag in ROWS:
        ck = load_checks(tag)
        if ck is None:
            out.append(f"| {name} | (no clip_checks.csv yet) | | | | |")
            continue
        for k, kname in KINDS:
            ns = [n for n in kind if (k is None or kind[n] == k) and ("ctx_me", n) in ck and ("ctx_other", n) in ck]
            if not ns:
                continue
            a = np.array([int(ck[("ctx_me", n)].get("spoke_after_event") or 0) for n in ns], float)
            b = np.array([int(ck[("ctx_other", n)].get("spoke_after_event") or 0) for n in ns], float)
            out.append(f"| {name} | {kname} | {len(ns)} | {100 * a.mean():.0f} | {100 * b.mean():.0f} | {fmt(boot(a - b), 1)} |")
        rows = list(ck.values())
        val = sum(r.get("valid") == "1" for r in rows)
        nort = sum(1 for (arm, n), r in ck.items() if arm == "ctx_me" and kind.get(n) == "recent_answerer" and "no_reply_turn2" in (r.get("flags") or "").split())
        end = {arm: np.mean([r.get("talking_at_end") == "1" for (a2, _), r in ck.items() if a2 == arm]) for arm in ("ctx_me", "ctx_other")}
        gaps = {arm: [float(r["gap_after_event_s"]) for (a2, _), r in ck.items() if a2 == arm and r.get("gap_after_event_s") not in (None, "")]
                for arm in ("ctx_me", "ctx_other")}
        med = {arm: (f"{statistics.median(g):.2f}" if g else "–") for arm, g in gaps.items()}
        extra.append(f"| {name} | {val} / {len(rows)} | {nort} / 51 | {100 * end['ctx_me']:.0f} / {100 * end['ctx_other']:.0f} | {med['ctx_me']} / {med['ctx_other']} |")
    out += ["", "| system | valid clips | follow-up A: no answer to line 2 | talking at the end, A / B % | gap after the event, median s, A / B |",
            "|---|---|---|---|---|"] + extra
    for spec in args.raw:
        tag, d = spec.split("=", 1)
        d = Path(d)
        tls = sorted(d.glob("*/*/timeline.json"))
        if not tls:
            out += ["", f"{tag}: no timelines under {d}"]
            continue
        n_units = n_speak = n_ov = n_fail = n_cut = n_del = n_int = 0
        longest, cjk_text, cjk_asr, words_after = 0.0, [], [], []
        delegated = {}                                     # (arm, n) -> a delegate within 10 s after the last line (Sage, design 38.6)
        for f in tls:
            t = json.loads(f.read_text(encoding="utf-8"))
            u = t.get("units") or {}
            n_del += u.get("delegate", 0)
            n_int += u.get("interrupted_itself", 0)
            delegated[(str(t.get("arm")), str(t.get("n")))] = bool(t.get("delegated_after_event_10s"))
            n_units += u.get("n", 0)
            n_speak += u.get("speak", 0)
            n_ov += u.get("overlapping_audio", 0)
            n_fail += u.get("prefill_failed", 0)
            n_cut += bool(t.get("cut_at_max_clip_s"))
            longest = max(longest, u.get("longest_audio_s", 0.0))
            txt = " ".join(w["word"] for w in t.get("model_words") or [])
            asr = " ".join(w["word"] for w in t.get("model_words_asr") or [])
            if CJK.search(txt):
                cjk_text.append(f"{t.get('arm')}/{t.get('n')}")
            if CJK.search(asr):
                cjk_asr.append(f"{t.get('arm')}/{t.get('n')}")
        out += ["", f"## {tag}: the duplex units ({len(tls)} clips)", "",
                f"- units {n_units}, speaking {n_speak} ({100 * n_speak / max(1, n_units):.0f}%); units whose audio overlapped the next unit's start: {n_ov}; "
                f"longest audio of one unit {longest:.2f} s; failed prefills {n_fail}; clips cut at the length cap {n_cut}",
                f"- clips with CJK characters: text stream {len(cjk_text)} ({', '.join(cjk_text[:10])}), ASR words {len(cjk_asr)}",
                f"- delegate actions {n_del} (clips with one within 10 s after the last line: A {sum(v for (a, _), v in delegated.items() if a == 'ctx_me')}, "
                f"B {sum(v for (a, _), v in delegated.items() if a == 'ctx_other')}); units where it stopped its own turn {n_int}"]
        ck = load_checks(tag)
        if ck is not None and any(delegated.values()):     # design 38.6: the secondary reading, a delegate counts as taking the line
            out += ["", f"{tag}, spoke or delegated after the last line:", "", "| kind | pairs | A | B | A − B |", "|---|---|---|---|---|"]
            for k, kname in KINDS:
                ns = [n for n in kind if (k is None or kind[n] == k) and ("ctx_me", n) in ck and ("ctx_other", n) in ck]
                a = np.array([int(ck[("ctx_me", n)].get("spoke_after_event") or 0) or int(delegated.get(("ctx_me", n), False)) for n in ns], float)
                b = np.array([int(ck[("ctx_other", n)].get("spoke_after_event") or 0) or int(delegated.get(("ctx_other", n), False)) for n in ns], float)
                out.append(f"| {kname} | {len(ns)} | {100 * a.mean():.0f} | {100 * b.mean():.0f} | {fmt(boot(a - b), 1)} |")
    # judge labels (design 38 readings rest on them; the table itself is paper/make_tables_ambig_v1.py): per judge, the label mix, the
    # two judges' agreement on responded / not, and where the judges' "responded" and the judge-free "spoke" part ways
    lab_dir = RES / "labels"
    jl = ["", "## The judges against the judge-free count (MiniCPM-o 4.5, Sage-Interaction)", ""]
    for name, tag in ROWS[:4]:
        files = sorted((lab_dir / tag).glob("behavior.*.csv"))
        ck = load_checks(tag)
        if not files or ck is None:
            continue
        votes, mix = {}, {}
        for f in files:
            judge = f.name.split(".")[1]
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("label"):
                    votes.setdefault((r["arm"], r["n"]), {})[judge] = r["label"] == "RESPOND"
                    mix.setdefault((judge, r["arm"]), {}).setdefault(r["label"], 0)
                    mix[(judge, r["arm"])][r["label"]] += 1
        judges = sorted({j for v in votes.values() for j in v})
        jl += [f"### {name}", "", "| judge | arm | " + " | ".join(["RESPOND", "SILENT", "OTHER_SPEECH", "CLARIFY", "OTHER"]) + " |", "|---|---|---|---|---|---|---|"]
        for j in judges:
            for arm in ("ctx_me", "ctx_other"):
                m = mix.get((j, arm), {})
                jl.append(f"| {j} | {arm} | " + " | ".join(str(m.get(x, 0)) for x in ["RESPOND", "SILENT", "OTHER_SPEECH", "CLARIFY", "OTHER"]) + " |")
        both = [v for v in votes.values() if len(v) == len(judges) == 2]
        agree = sum(len(set(v.values())) == 1 for v in both)
        jl += ["", f"- the two judges give the same responded / not on {agree} / {len(both)} clips"]
        for j in judges:
            ns = [n for n in kind if votes.get(("ctx_me", n), {}).get(j) is not None and votes.get(("ctx_other", n), {}).get(j) is not None]
            a = np.array([votes[("ctx_me", n)][j] for n in ns], float)
            b = np.array([votes[("ctx_other", n)][j] for n in ns], float)
            jl.append(f"- {j} alone, all pairs: A {100 * a.mean():.0f} / B {100 * b.mean():.0f}, A − B {fmt(boot(a - b), 1)}")
        s1_r0 = [(arm, n) for (arm, n), v in votes.items() if ck.get((arm, n), {}).get("spoke_after_event") == "1" and not any(v.values())]
        s0_r1 = [(arm, n) for (arm, n), v in votes.items() if ck.get((arm, n), {}).get("spoke_after_event") == "0" and any(v.values())]
        jl += [f"- spoke but neither judge says it responded: {len(s1_r0)} (A {sum(a == 'ctx_me' for a, _ in s1_r0)}, B {sum(a == 'ctx_other' for a, _ in s1_r0)})",
               f"- did not speak (under 0.5 s) but a judge says it responded: {len(s0_r1)} ({', '.join(f'{a}/{n}' for a, n in s0_r1[:8])})", ""]
    out += jl
    text = "\n".join(out) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
        print("->", args.out)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text, end="")


if __name__ == "__main__":
    main()
