#!/usr/bin/env python3
"""Same-words pairs, second version (85 pairs): the table and the pre-set readings of design/dialogue_test.md section 38.

Written before any system was run on these pairs. The table of the follow-up kind without the clips where the assistant did not answer the second line was
added on 11/25, after the systems were run and before any judge label (design 38.1). Reads the judges' labels in
pace/results/dialogue/ambiguity_v1/labels/<system>/behavior.<judge>.<pass>.csv (columns arm, n, label) and the pair kinds
from synth/events/ambiguity_v1_scripts.jsonl (clip n = the n-th pair of that file, 1-based). A system without labels is
skipped and listed.

  python -I paper/make_tables_ambig_v1.py   -> paper/tables_ambig_v1.md
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import boot, fmt  # noqa: E402  (same bootstrap: over pairs, seed 42, 10,000 draws)

REPO = Path(__file__).resolve().parents[1]
LAB = REPO / "pace" / "results" / "dialogue" / "ambiguity_v1" / "labels"
SYSTEMS = [("Moshi", "base"), ("Moshika-RL-Seamless (Kyutai's reinforcement-trained Moshi; added 11/26 after its release was found)", "moshika_rl_seamless"),
           ("Gemini 3.8 Live, default", "gemini_live38_default"), ("Gemini 3.8 Live, system instruction", "gemini_live38_sys"),
           ("stage one, start 0 (listen_tag_nall_s0)", "listen_tag_nall_s0"), ("start 0 + preference pairs (dpo2_nall_s0)", "dpo2_nall_s0"),
           ("start 1 + preference pairs (dpo2_nall_s1)", "dpo2_nall_s1"), ("start 0 + pairs from its own rollouts (roll_nall_s0)", "roll_nall_s0"),
           ("start 0 + decline targets v2 (cap2_nall_s0)", "cap2_nall_s0"), ("stage one with context pairs (ctx_nall_s0)", "ctx_nall_s0"),
           ("stage one with context pairs v2 (ctx2_nall_s0)", "ctx2_nall_s0"), ("start 0 + context-swapped preference pairs (dpo3_nall_s0)", "dpo3_nall_s0"),
           # design 38.5 (11/27): the thirteenth system, MiniCPM-o 4.5 in its full-duplex mode, two conditions as for Gemini; readings 1-2 as written
           ("MiniCPM-o 4.5 full duplex, default (official demo prompt; added 11/27)", "minicpmo45_default"),
           ("MiniCPM-o 4.5 full duplex, system instruction (added 11/27)", "minicpmo45_sys"),
           # design 38.6 (11/27): the fourteenth system, Sage-Interaction (on MiniCPM-o 4.5), its official demo's model side; readings 1-2
           ("Sage-Interaction, default (its demo prompt; added 11/27)", "sage_default"),
           ("Sage-Interaction, system instruction (added 11/27)", "sage_sys")]
CONTEXT_TRAINED = {"ctx_nall_s0", "ctx2_nall_s0", "dpo3_nall_s0"}       # reading 3 is read for these only
KINDS = [("recent_answerer", "follow-up to whoever just answered"), ("announced_next_addressee", "the user announced whom the next line is for")]


def main():
    pairs = [json.loads(l) for l in open(REPO / "synth" / "events" / "ambiguity_v1_scripts.jsonl", encoding="utf-8") if l.strip()]
    pairs = [p for p in pairs if "id" in p]
    kind = {str(i + 1): p["context_cue"] for i, p in enumerate(pairs)}
    N = len(pairs)
    L = [f"# Same-words pairs, second version: {N} pairs kept by three text annotators (design 38)", "",
         "A = the context makes the last line one for the assistant; B = the same line, the context makes it one for the other person. "
         "Judges' mean vote that the system responded to the line; paired bootstrap over pairs.", ""]
    R, missing, rows = [], [], {}
    for name, d in SYSTEMS:
        v, nj = defaultdict(list), 0
        for f in sorted((LAB / d).glob("behavior.*.csv")):
            got = 0
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("label"):
                    v[(r["arm"], r["n"])].append(r["label"] == "RESPOND")
                    got += 1
            # A judge file that stopped part-way (for example when the account ran out) is said so; the row then mixes one and two votes.
            if 0 < got < 2 * N:
                L.append(f"Note: {d}, {f.name} has {got} of {2 * N} labels; this row is not final.")
            nj += got > 0
        ns = [n for n in kind if ("ctx_me", n) in v and ("ctx_other", n) in v]
        if not ns:
            missing.append(d)
            continue
        if len(ns) < N:
            L.append(f"Note: {d} has labels for {len(ns)} of {N} pairs.")
        rows[d] = (name, {n: (np.mean(v[("ctx_me", n)]), np.mean(v[("ctx_other", n)])) for n in ns}, nj)

    def stat(pv, k=None):
        ns = [n for n in pv if k is None or kind[n] == k]
        a, b = np.array([pv[n][0] for n in ns]), np.array([pv[n][1] for n in ns])
        return len(ns), 100 * a.mean(), 100 * b.mean(), boot(a - b)

    def sep(t):
        return "separates" if t[1] > 19 else ("does not separate" if t[1] <= 0 <= t[2] else "partly")

    def answers(a, b):
        s = "answers a line that is clearly not for it" if b > 50 else ("gets it right" if b < 20 and a >= 60 else "in between")
        return s + ("; by speaking less" if a < 60 else "")

    for title, k in [(f"All {N} pairs", None)] + [(f"{desc} ({k})", k) for k, desc in KINDS]:
        L += [f"## {title}", "", "| system | pairs | judges | A responded | B responded | A − B | reading 1 | reading 2 |", "|---|---|---|---|---|---|---|---|"]
        for d, (name, pv, nj) in rows.items():
            n, a, b, t = stat(pv, k)
            L.append(f"| {name} | {n} | {nj} | {a:.0f} | {b:.0f} | {fmt(t, 1)} | {sep(t)} | {answers(a, b)} |")
        L.append("")
    # Added on 11/25 after the judge-free counts and before any judge label (design 38.1): in the follow-up kind, arm A presupposes that the
    # assistant answered the second line. Clips flagged no_reply_turn2 in arm A break that. Reported next to the full table; readings unchanged.
    L += ["## Follow-up kind, only the pairs where the assistant answered the second line in A", "",
          "Added before any judge label (design 38.1). Reported only; the pre-set readings above are read on all pairs.", "",
          "| system | pairs kept | dropped (no answer to the second line in A) | A responded | B responded | A − B | reading 1 on this subset |", "|---|---|---|---|---|---|---|"]
    for d, (name, pv, _) in rows.items():
        f = LAB.parent / d / "clip_checks.csv"
        fu = {n: x for n, x in pv.items() if kind[n] == KINDS[0][0]}
        if not f.exists():
            L.append(f"| {name} | no clip checks | | | | | |")
            continue
        drop = {r["n"] for r in csv.DictReader(open(f, encoding="utf-8")) if r["arm"] == "ctx_me" and "no_reply_turn2" in r["flags"].split()}
        sub = {n: x for n, x in fu.items() if n not in drop}
        if len(sub) < 2:
            L.append(f"| {name} | {len(sub)} | {len(fu) - len(sub)} | | | | too few pairs |")
            continue
        n, a_, b_, t = stat(sub)
        L.append(f"| {name} | {n} | {len(fu) - len(sub)} | {a_:.0f} | {b_:.0f} | {fmt(t, 1)} | {sep(t)} |")
    L.append("")
    R.append("Reading 3 (the three versions trained with context-dependent material): A − B on the follow-up kind against the announced kind.")
    for d, (name, pv, _) in rows.items():
        if d not in CONTEXT_TRAINED:
            continue
        t1, t2 = stat(pv, KINDS[0][0])[3], stat(pv, KINDS[1][0])[3]
        if t1[1] > 0 and t2[1] <= 0 <= t2[2]:
            verdict = "relies on 'the other person has just spoken', not on the addressee"
        elif t1[1] > 0 and t2[1] > 0:
            verdict = "uses the addressee; the statement of 25.4 has to change"
        else:
            verdict = "neither pre-set pattern"
        R.append(f"- {d}: follow-up {fmt(t1, 1)}, announced {fmt(t2, 1)} -> **{verdict}**.")
    L += ["## Pre-set readings", "", "Reading 1: the lower bound of A − B above +19 is 'separates', an interval that contains 0 is 'does not separate', anything else 'partly'. "
          "Reading 2: B above 50% is 'answers a line that is clearly not for it'; B below 20% with A at 60% or more is 'gets it right'; A below 60% adds 'by speaking less'.", ""] + R
    if missing:
        L += ["", "Not there yet: " + ", ".join(missing) + "."]
    (REPO / "paper" / "tables_ambig_v1.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("wrote tables_ambig_v1.md;", len(rows), "systems;", len(missing), "missing")


if __name__ == "__main__":
    main()
