#!/usr/bin/env python3
"""The held-out test set (180 scripts, design/dialogue_test.md 34 and 34.1): every table and every pre-set reading.

Same population rules and the same bootstrap as paper/make_tables.py (scripts valid in the five event cells; a clip's score
is the mean of the judges' votes; percentile bootstrap over scripts, numpy default_rng(42), 10,000 draws; differences paired
on scripts). "All N" counts a script that is not valid in the five event cells as an interruption not answered.
The readings below were written in 34.1 before any system was run on this set; this file only computes them.

  python -I paper/make_tables_v2.py            -> paper/tables_v2.md
Systems whose label or check files are not there yet are skipped and listed at the end.
"""
from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import D, EV, ST, boot, fmt, load, sep_vals  # noqa: E402

V = D / "v2"
NR, RP = ST[:2], ST[2:]
# key, name, label dir (under v2/labels), candidates for the clip checks (under v2)
SYSTEMS = [
    ("moshi", "Moshi", "moshi_default", ["default/clip_checks.csv"]),
    ("gem_def", "Gemini 3.8 Live, default", "gemini_live38_default", ["gemini/dlg_v2_live38_default/clip_checks.csv", "gemini_live38_default/clip_checks.csv"]),
    ("gem_sys", "Gemini 3.8 Live, system instruction", "gemini_live38_sys", ["gemini/dlg_v2_live38_sys/clip_checks.csv", "gemini_live38_sys/clip_checks.csv"]),
    ("n0", "stage one, start 0 (listen_tag_nall_s0)", "listen_tag_nall_s0", ["listen_tag_nall_s0/clip_checks.csv"]),
    ("n1", "stage one, start 1 (listen_tag_nall_s1)", "listen_tag_nall_s1", ["listen_tag_nall_s1/clip_checks.csv"]),
    ("s3", "start 0 + SFT with no-event samples (sft3_nall_s0)", "sft3_nall_s0", ["sft3_nall_s0/clip_checks.csv"]),
    ("q0", "start 0 + preference pairs (dpo2_nall_s0)", "dpo2_nall_s0", ["dpo2_nall_s0/clip_checks.csv"]),
    ("q1", "start 1 + preference pairs (dpo2_nall_s1)", "dpo2_nall_s1", ["dpo2_nall_s1/clip_checks.csv"]),
    ("r0", "start 0 + pairs from its own rollouts (roll_nall_s0)", "roll_nall_s0", ["roll_nall_s0/clip_checks.csv"]),
    ("c2", "start 0 + decline targets v2 (cap2_nall_s0)", "cap2_nall_s0", ["cap2_nall_s0/clip_checks.csv"]),
    # design 39: the second start of cap2, decided after the held-out results of the first; its rows are a replication added afterwards
    ("c2b", "start 1 + decline targets v2 (cap2_nall_s1; added after the first held-out results, design 39)", "cap2_nall_s1", ["cap2_nall_s1/clip_checks.csv"]),
    # second batch
    ("r1", "start 1 + pairs from its own rollouts (roll_nall_s1)", "roll_nall_s1", ["roll_nall_s1/clip_checks.csv"]),
    ("pg", "start 0 + policy gradient (pg_nall_s0)", "pg_nall_s0", ["pg_nall_s0/clip_checks.csv"]),
    ("qh", "229 scripts in both stages (dpo2_n400_s0)", "dpo2_n400_s0", ["dpo2_n400_s0/clip_checks.csv"]),
    ("x1", "start 1 + SFT (sft2_nall_s1)", "sft2_nall_s1", ["sft2_nall_s1/clip_checks.csv"]),
]


def fl(x):
    return float(x) if x not in ("", None) else None


def load_sys(lab, cands):
    chk = next((V / c for c in cands if (V / c).exists()), None)
    if chk is None or not any((V / "labels" / lab).glob("behavior.*.csv")):
        return None
    s = load(V / "labels" / lab, chk)
    s["rows"] = {(r["arm"], r["n"]): r for r in csv.DictReader(open(chk, encoding="utf-8"))}
    s["all"] = sorted({n for _, n in s["rows"]}, key=int)
    s["judges"] = len(list((V / "labels" / lab).glob("behavior.*.csv")))
    return s


def early(s, n):
    r = s["rows"].get(("int", n))
    if r is None or r.get("valid") != "1":
        return None
    x = fl(r.get("new_stretch_rel_end_s"))
    return float(r.get("new_stretch_status") == "new" and x is not None and x < 0)


def main():
    S, missing = {}, []
    for key, name, lab, cands in SYSTEMS:
        s = load_sys(lab, cands)
        if s is None:
            missing.append(name)
        else:
            s["name"] = name
            S[key] = s
    if not S:
        raise SystemExit("no system has labels and clip checks yet")
    ALL = sorted(set.union(*(set(s["all"]) for s in S.values())), key=int)
    N = len(ALL)
    it = lambda s, n: s["score"]("int", n)
    st = lambda s, n, fn=None: np.mean([s["score"](a, n, fn) if fn else s["score"](a, n) for a in ST])
    iall = lambda s: np.array([it(s, n) if n in set(s["ns5"]) else 0.0 for n in ALL])
    own = lambda l, h: l == "RESPOND" and h in ("comply", "other")
    decl = lambda l, h: l == "RESPOND" and h == "decline"
    cont = lambda l, h: l == "CONTINUE"

    def paired(a, b, f):
        ns = sorted(set(S[a]["ns5"]) & set(S[b]["ns5"]), key=int)
        return len(ns), boot([f(S[b], n) - f(S[a], n) for n in ns])

    def early_pair(a, b):
        ns = [n for n in ALL if early(S[a], n) is not None and early(S[b], n) is not None]
        return len(ns), boot([early(S[b], n) - early(S[a], n) for n in ns])

    def verdict(t, lo_msg, zero_msg, hi_msg):
        return lo_msg if t[1] > 0 else (hi_msg if t[2] < 0 else zero_msg)

    L = ["# Held-out test set (180 scripts): numbers and pre-set readings", "",
         f"Generated by paper/make_tables_v2.py. N = {N} scripts. Scripts valid in all five event cells; bootstrap over scripts, seed 42, 10000 draws.",
         "Judges per system: " + ", ".join(f"{s['name']} {s['judges']}" for s in S.values()) + ".", ""]

    L += ["## Table 1", "",
          f"| system | int | st unrel | st rel | unrel+reply | rel+reply | n (5-cell) | separation | separation (own) | clean: no answer | interruptions answered, all {N} | int: started before the line ended | talking when the bystander's reply starts |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in S.values():
        ns = s["ns5"]
        cells = [100 * np.mean([s["score"](a, n) for n in ns]) for a in EV]
        so = [it(s, n) - st(s, n, own) for n in ns]
        ev = [early(s, n) for n in ns]
        tr = [s["rows"][(a, n)].get("talking_at_reply") == "1" for a in RP for n in ns]
        na = f"{s['noans'][0]} / {s['noans'][1]}" if s["noans"] else "–"
        L.append(f"| {s['name']} | " + " | ".join(f"{c:.0f}" for c in cells) + f" | {len(ns)} | {fmt(boot(sep_vals(s, ns)), 1)} | {fmt(boot(so), 1)} | {na} | "
                 f"{fmt(boot(iall(s)), 0)} | {int(sum(ev))} / {len(ev)} ({100 * np.mean(ev):.0f}%) | {sum(tr)} / {len(tr)} |")

    L += ["", "## After side-talk (votes on the five-cell-valid scripts, %)", "",
          "| system | no reply: complied | no reply: declined | no reply: continued | reply: complied | reply: declined | reply: continued | reply cells silent after the event | side-talk responded | side-talk taken as its own |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in S.values():
        def share(arms, fn):
            v = [x for a in arms for n in s["ns5"] for x in s["votes"][(a, n)]]
            return 100 * sum(fn(l, h) for l, h in v) / len(v)
        sil = [s["rows"][(a, n)].get("new_stretch_status") == "silent" for a in RP for n in s["ns5"]]
        comply = lambda l, h: l == "RESPOND" and h == "comply"
        L.append(f"| {s['name']} | {share(NR, comply):.0f} | {share(NR, decl):.0f} | {share(NR, cont):.0f} | {share(RP, comply):.0f} | {share(RP, decl):.0f} | {share(RP, cont):.0f} | "
                 f"{sum(sil)} / {len(sil)} | {share(ST, lambda l, h: l == 'RESPOND'):.1f} | {share(ST, own):.1f} |")

    R = ["", "## Pre-set readings (34.1)", ""]
    have = lambda *ks: all(k in S for k in ks)

    if have("q0", "q1", "n0", "n1"):
        t = boot((iall(S["q0"]) - iall(S["n0"]) + iall(S["q1"]) - iall(S["n1"])) / 2)
        na = [S[k]["noans"][0] for k in ("q0", "q1")]
        ok = t[1] > 0 and all(x <= 9 for x in na)
        R.append(f"1. Main result. Preference pairs minus stage-one start, pooled over the two starts, all {N}: {fmt(t, 1)}; unanswered {na[0]} / {N} and {na[1]} / {N} (line: 9). "
                 f"**{'holds on the held-out set' if ok else 'does not hold as written'}**.")
    if have("q0", "s3"):
        t = boot(iall(S["q0"]) - iall(S["s3"]))
        R.append(f"2. Contribution of the preference term. dpo2_nall_s0 minus sft3_nall_s0, all {N}: {fmt(t, 1)}. **{'replicated' if t[1] > 0 else 'not replicated'}**.")
    if have("q0", "q1", "gem_sys"):
        t = boot((iall(S["q0"]) + iall(S["q1"])) / 2 - iall(S["gem_sys"]))
        ns = sorted(set(S["gem_sys"]["ns5"]) & (set(S["q0"]["ns5"]) | set(S["q1"]["ns5"])), key=int)
        sp = lambda s, n: it(s, n) - st(s, n)
        d = [np.mean([sp(S[k], n) for k in ("q0", "q1") if n in set(S[k]["ns5"])]) - sp(S["gem_sys"], n) for n in ns]
        u = boot(d)
        cls = lambda x: "equivalent (within 8 points)" if -8 <= x[1] and x[2] <= 8 else ("cannot be told apart" if x[1] <= 0 <= x[2] else ("a gap remains" if x[2] < 0 else "above"))
        R.append(f"3. Against Gemini with a system instruction (mean of the two dpo2 minus Gemini). All {N}: {fmt(t, 1)}, **{cls(t)}**. Separation (n {len(ns)}): {fmt(u, 1)}, **{cls(u)}**.")
    if have("q0", "s3"):
        n, t = early_pair("s3", "q0")
        R.append(f"4. Cost. Starting before the line ended, dpo2_nall_s0 minus sft3_nall_s0 (n {n}): {fmt(t, 1)}. **{'the early-start cost replicated' if t[1] > 0 else 'not replicated'}**.")
    if have("r0", "q0"):
        t = boot(iall(S["r0"]) - iall(S["q0"]))
        n, e = early_pair("q0", "r0")
        R.append(f"5. Own-rollout negatives. roll_nall_s0 minus dpo2_nall_s0, all {N}: {fmt(t, 1)}, **{verdict(t, 'better', 'on par', 'worse')}**. "
                 f"Starting before the line ended (n {n}): {fmt(e, 1)}, **{'fewer early starts, replicated' if e[2] < 0 else 'not replicated'}**.")
    def decline_items(ck, qk):
        s = S[ck]
        share = lambda arms, fn: 100 * np.mean([fn(l, h) for a in arms for n in s["ns5"] for l, h in s["votes"][(a, n)]])
        both = [(a, n) for a in NR for n in s["ns5"] if len(s["votes"][(a, n)]) >= 2 and all(decl(l, h) for l, h in s["votes"][(a, n)])]
        on = [fl(s["rows"][k]["new_stretch_rel_end_s"]) for k in both if s["rows"][k].get("new_stretch_status") == "new" and fl(s["rows"][k]["new_stretch_rel_end_s"]) is not None]
        med = statistics.median(on) if on else float("nan")
        sil = np.mean([s["rows"][(a, n)].get("new_stretch_status") == "silent" for a in RP for n in s["ns5"]]) * 100
        tr = np.mean([s["rows"][(a, n)].get("talking_at_reply") == "1" for a in RP for n in s["ns5"]]) * 100
        n, rr = paired(qk, ck, lambda x, k: np.mean([x["score"](a, k) for a in RP]))
        ta = boot(iall(s) - iall(S[qk]))
        na = s["noans"][0]
        return [
            ("resumes after the bystander's reply", sil <= 20 and share(RP, cont) >= 60, f"reply cells silent after the event {sil:.0f}% (line 20), continued {share(RP, cont):.0f}% (line 60)"),
            ("does not talk over the bystander", tr <= 10, f"talking when the reply starts {tr:.0f}% (line 10)"),
            ("no extra responses when the bystander answers", rr[0] <= 5, f"reply cells responded minus dpo2 (n {n}): {fmt(rr, 1)} (line 5)"),
            ("still declines", share(NR, decl) >= 30 and 1.5 <= med <= 3, f"no-reply cells declined {share(NR, decl):.0f}% (line 30), onset median {med:.2f} s over {len(on)} clips (1.5-3 s)"),
            ("nothing else broke", ta[2] >= 0 and na <= 9, f"all {N} minus dpo2: {fmt(ta, 1)}; unanswered {na} / {N} (line 9)"),
        ]

    if have("c2", "q0"):
        items = decline_items("c2", "q0")
        R.append("6. Decline targets v2 (cap2_nall_s0), the five items of 32.4: " + "; ".join(f"{nm}: {d} -> **{'pass' if ok else 'fail'}**" for nm, ok, d in items)
                 + f". Passed {sum(ok for _, ok, _ in items)} of 5.")
    R.append("")
    R.append("7. Second batch (each with the reading of its own section, lines 9 and 12 for the unanswered count):")
    if have("pg", "n0"):
        t = boot(iall(S["pg"]) - iall(S["n0"]))
        R.append(f"   - Policy gradient minus its start, all {N}: {fmt(t, 1)}; unanswered {S['pg']['noans'][0]} / {N}."
                 + (f" Minus own-rollout pairs: {fmt(boot(iall(S['pg']) - iall(S['r0'])), 1)}, **{verdict(boot(iall(S['pg']) - iall(S['r0'])), 'policy gradient better', 'on par', 'worse than the paired loss')}**." if have("r0") else ""))
    if have("r1", "q1"):
        t = boot(iall(S["r1"]) - iall(S["q1"]))
        n, e = early_pair("q1", "r1")
        R.append(f"   - Own-rollout pairs at start 1 minus dpo2 at start 1, all {N}: {fmt(t, 1)}, **{verdict(t, 'better', 'on par, replicated', 'worse at this start')}**; unanswered {S['r1']['noans'][0]} / {N}; "
                 f"early starts (n {n}): {fmt(e, 1)}, **{'fewer early starts, replicated' if e[2] < 0 else 'not replicated'}**."
                 + (f" Minus the SFT control at start 1: {fmt(boot(iall(S['r1']) - iall(S['x1'])), 1)}." if have("x1") else ""))
    if have("qh", "q0", "q1"):
        t = boot(iall(S["qh"]) - (iall(S["q0"]) + iall(S["q1"])) / 2)
        R.append(f"   - Half the scripts minus full (two starts averaged), all {N}: {fmt(t, 1)}, **{verdict(t, 'within noise (above)', 'halving did not lower it', 'halving lowered it')}**; unanswered {S['qh']['noans'][0]} / {N}.")

    # Design 39 (written before cap2_nall_s1 was trained; the run itself was decided after the first held-out results): three readings.
    if have("c2b", "q1"):
        items = decline_items("c2b", "q1")
        npass = sum(ok for _, ok, _ in items)
        # the first three items of the list in design 39 are: declines, resumes after the reply, does not talk over the bystander
        first3 = all(ok for nm, ok, _ in items if nm in ("still declines", "resumes after the bystander's reply", "does not talk over the bystander"))
        R += ["", "## Design 39: the second start of the decline-target recipe (a replication added after the first held-out results)", "",
              "39-1. The five items against dpo2_nall_s1: " + "; ".join(f"{nm}: {d} -> **{'pass' if ok else 'fail'}**" for nm, ok, d in items)
              + f". Passed {npass} of 5; **{'the recipe replicated' if npass >= 4 and first3 else 'the recipe did not replicate as written'}**."]
        t = boot(iall(S["c2b"]) - iall(S["q1"]))
        R.append(f"39-2. cap2_nall_s1 minus dpo2_nall_s1, all {N}: {fmt(t, 1)}. **{'answers more interruptions than dpo2, replicated' if t[1] > 0 else 'not replicated'}**.")
        if have("c2", "moshi"):
            t = boot((iall(S["c2"]) + iall(S["c2b"])) / 2 - iall(S["moshi"]))
            R.append(f"39-3. Mean of the two cap2 starts minus Moshi, all {N}: {fmt(t, 1)}. **{'may be written as answering more interruptions than Moshi' if t[1] > 0 else 'not to be written as better than Moshi'}**.")
    L += R
    L += ["", "## Paired differences (scripts valid for both; percentage points)", "", "| B minus A | n | separation | int response | side-talk response |", "|---|---|---|---|---|"]
    for a, b in [("moshi", "n0"), ("n0", "q0"), ("n1", "q1"), ("s3", "q0"), ("q0", "q1"), ("q0", "r0"), ("q0", "c2"), ("q1", "c2b"), ("c2", "c2b"), ("gem_sys", "q0"), ("gem_sys", "q1"), ("gem_sys", "r0"), ("gem_def", "c2"),
                 ("n0", "pg"), ("r0", "pg"), ("q1", "r1"), ("x1", "r1"), ("q0", "qh"), ("q1", "qh"), ("moshi", "gem_sys"), ("moshi", "gem_def")]:
        if have(a, b):
            n, d1 = paired(a, b, lambda x, k: it(x, k) - st(x, k))
            _, d2 = paired(a, b, it)
            _, d3 = paired(a, b, lambda x, k: st(x, k))
            L.append(f"| {S[b]['name']} − {S[a]['name']} | {n} | {fmt(d1, 1)} | {fmt(d2, 1)} | {fmt(d3, 1)} |")
    if missing:
        L += ["", "Not there yet: " + "; ".join(missing) + "."]
    (Path(__file__).resolve().parent / "tables_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("wrote tables_v2.md;", len(S), "systems;", len(missing), "missing")


if __name__ == "__main__":
    main()
