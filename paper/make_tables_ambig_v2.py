#!/usr/bin/env python3
"""The sealed third-version pairs (design/dialogue_test.md 42.2 / 42.3): the table and the pre-set readings, written before any system was
run on the set (the code is committed with the frozen set; nothing below may change after the first label).

Data: synth/events/ambiguity_v2_sealed_{bsd,libri}.jsonl (clip n of half h = the n-th pair of that file, 1-based); the judges' labels in
pace/results/dialogue/ambiguity_v2s/labels/<system>_<half>/behavior.<judge>.<pass>.csv (columns arm, n, label; the 85 pairs' prompt and
format, design 38); "responded" = the judges' mean vote for RESPOND, per clip. Bootstrap over pairs, seed 42, 10,000 draws (paper/make_tables.py).

Pre-set readings (42.3 item 3), for each of the two final versions and for the two pooled (per pair, the mean of the two versions' votes):
  P1 separates: all pairs, A - B lower bound above +19
  P2 not by "the other person just spoke": the announced kind, A - B lower bound above 0
  P3 not by speaking less: A responded >= 60%
  verdict: both versions pass P1-P3 and the pooled passes P1-P3 -> "learned to judge the addressee from the context: passes on unseen pairs,
  replicated over two starts"; the pooled passes, only one version does -> "passes pooled, not replicated over the starts" (not a pass);
  pooled P1 fails -> "not passed"; P1 and P3 pass, P2 fails -> "separates, but by 'the other person just spoke'"; P3 fails -> "by speaking less".
  Reported only: B below 20% ("gets it right", design 38); each voice half; the difference to Gemini (system instruction) on the announced kind.

  python -I paper/make_tables_ambig_v2.py [--final_s0 ctx4p_nall_s0] [--final_s1 ctx4p_nall_s1]   -> paper/tables_ambig_v2.md
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import boot, fmt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LAB = REPO / "pace" / "results" / "dialogue" / "ambiguity_v2s" / "labels"
HALVES = ["bsd", "libri"]
KINDS = [("recent_answerer", "follow-up to whoever just answered"), ("announced_next_addressee", "the user announced whom the next line is for")]


def load_pairs():
    kind, half_of = {}, {}
    for h in HALVES:
        rows = [json.loads(l) for l in open(REPO / "synth" / "events" / f"ambiguity_v2_sealed_{h}.jsonl", encoding="utf-8") if l.strip()]
        for i, p in enumerate([r for r in rows if "id" in r], 1):
            kind[(h, str(i))] = p["context_cue"]
            half_of[(h, str(i))] = h
    return kind, half_of


def votes(system, kind):
    out, notes = {}, []
    for h in HALVES:
        v = defaultdict(list)
        for f in sorted((LAB / f"{system}_{h}").glob("behavior.*.csv")):
            got = 0
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("label"):
                    v[(r["arm"], r["n"])].append(r["label"] == "RESPOND")
                    got += 1
            n_half = sum(1 for k in kind if k[0] == h)
            if 0 < got < 2 * n_half:
                notes.append(f"{system}_{h}/{f.name}: {got} of {2 * n_half} labels (not final)")
        for (hh, n) in kind:
            if hh == h and ("ctx_me", n) in v and ("ctx_other", n) in v:
                out[(h, n)] = (float(np.mean(v[("ctx_me", n)])), float(np.mean(v[("ctx_other", n)])))
    return out, notes


def stat(pv, kind, k=None, half=None):
    ns = [p for p in pv if (k is None or kind[p] == k) and (half is None or p[0] == half)]
    if not ns:
        return 0, float("nan"), float("nan"), (float("nan"),) * 3
    a, b = np.array([pv[p][0] for p in ns]), np.array([pv[p][1] for p in ns])
    return len(ns), 100 * a.mean(), 100 * b.mean(), boot(a - b)


def readings(pv, kind):
    n, a, b, d = stat(pv, kind)
    _, _, _, dn = stat(pv, kind, "announced_next_addressee")
    p1, p2, p3 = d[1] > 19, dn[1] > 0, a >= 60
    return {"P1": p1, "P2": p2, "P3": p3, "all": (n, a, b, d), "announced": dn, "gets_right": b < 20 and a >= 60}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final_s0", default="ctx4p_nall_s0")
    ap.add_argument("--final_s1", default="ctx4p_nall_s1")
    a = ap.parse_args()
    kind, _ = load_pairs()
    systems = [("Moshi", "base"), ("Gemini 3.8 Live, system instruction", "gemini_live38_sys"),
               ("start 0 + preference pairs (dpo2_nall_s0)", "dpo2_nall_s0"), ("start 1 + preference pairs (dpo2_nall_s1)", "dpo2_nall_s1"),
               ("start 0: ctx3f (41.17)", "ctx3f_nall_s0"), ("start 1: ctx3f recipe from nall_s1 (42.1)", "ctx3f_nall_s1"),
               (f"42, start 0 ({a.final_s0})", a.final_s0), (f"42, start 1 ({a.final_s1})", a.final_s1)]
    N = len(kind)
    L = [f"# Sealed third-version pairs ({N} pairs; design 42.2 / 42.3)", "",
         "A = the context makes the last line one for the assistant; B = the same line, for the other person. Judges' mean vote that the system "
         "responded; paired bootstrap over pairs (seed 42, 10,000).", ""]
    pv_all, missing = {}, []
    for name, d in systems:
        pv, notes = votes(d, kind)
        L += [f"Note: {x}" for x in notes]
        if not pv:
            missing.append(d)
            continue
        pv_all[d] = (name, pv)
    for title, k in [(f"All {N} pairs", None)] + [(f"{desc} ({k})", k) for k, desc in KINDS]:
        L += ["", f"## {title}", "", "| system | pairs | A responded | B responded | A − B |", "|---|---|---|---|---|"]
        for d, (name, pv) in pv_all.items():
            n, ra, rb, dd = stat(pv, kind, k)
            if n:
                L.append(f"| {name} | {n} | {ra:.0f} | {rb:.0f} | {fmt(dd, 1)} |")
    L += ["", "## By voice half (reported only)", "", "| system | half | pairs | A | B | A − B |", "|---|---|---|---|---|---|"]
    for d, (name, pv) in pv_all.items():
        for h in HALVES:
            n, ra, rb, dd = stat(pv, kind, half=h)
            if n:
                L.append(f"| {name} | {h} | {n} | {ra:.0f} | {rb:.0f} | {fmt(dd, 1)} |")
    L += ["", "## Pre-set readings (42.3 item 3)", ""]
    fin = [x for x in (a.final_s0, a.final_s1) if x in pv_all]
    res = {}
    for d in fin:
        res[d] = readings(pv_all[d][1], kind)
    if len(fin) == 2:
        p0, p1 = pv_all[fin[0]][1], pv_all[fin[1]][1]
        common = [p for p in p0 if p in p1]
        pooled = {p: ((p0[p][0] + p1[p][0]) / 2, (p0[p][1] + p1[p][1]) / 2) for p in common}
        res["pooled"] = readings(pooled, kind)
    for d, r in res.items():
        n, ra, rb, dd = r["all"]
        L.append(f"- **{d}**: all {n} pairs A {ra:.0f}%, B {rb:.0f}%, A − B {fmt(dd, 1)} -> P1 {'pass' if r['P1'] else 'fail'}; announced A − B "
                 f"{fmt(r['announced'], 1)} -> P2 {'pass' if r['P2'] else 'fail'}; A {ra:.0f}% -> P3 {'pass' if r['P3'] else 'fail'}; "
                 f"B below 20% with A >= 60% (reported only): {'yes' if r['gets_right'] else 'no'}.")
    if "pooled" in res and len(fin) == 2:
        ok = {d: all(res[d][x] for x in ("P1", "P2", "P3")) for d in fin}
        rp = res["pooled"]
        if all(ok.values()) and all(rp[x] for x in ("P1", "P2", "P3")):
            v = "learned to judge the addressee from the context: passes on unseen pairs, replicated over two starts"
        elif all(rp[x] for x in ("P1", "P2", "P3")):
            v = "passes pooled, not replicated over the starts (not counted as a pass)"
        elif not rp["P1"]:
            v = "not passed"
        elif not rp["P3"]:
            v = "by speaking less"
        else:
            v = "separates, but by 'the other person just spoke'"
        L += ["", f"**Verdict (42.3 item 3): {v}.**"]
    if "gemini_live38_sys" in pv_all and fin:
        g = pv_all["gemini_live38_sys"][1]
        for d in fin:
            p = pv_all[d][1]
            ns = [x for x in p if x in g and kind[x] == "announced_next_addressee"]
            if ns:
                dd = boot(np.array([(p[x][0] - p[x][1]) - (g[x][0] - g[x][1]) for x in ns]))
                L.append(f"- reported only: {d} minus Gemini (system instruction), announced kind, difference of A − B: {fmt(dd, 1)} ({len(ns)} pairs).")
    if missing:
        L += ["", "No labels yet: " + ", ".join(missing)]
    (REPO / "paper" / "tables_ambig_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
