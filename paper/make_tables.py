#!/usr/bin/env python3
"""Every number of paper/draft.tex from the label files, one population and one fixed seed (round-1 review, P0).

Population: per system, the scripts valid in all five event cells ("5-cell"); the sensitivity column also requires the
clean pass to be valid ("6-cell"). A clip's score is the mean of the judges' RESPOND votes. Intervals: percentile bootstrap
over scripts, numpy default_rng(42), 10,000 draws, scripts in sorted order. Differences between systems are paired on the
scripts valid for both.

  python -I paper/make_tables.py            -> paper/tables.md
numpy only.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
D = REPO / "pace" / "results" / "dialogue"
EV = ["int", "st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far"]
ST = EV[1:]
NB, SEED = 10000, 42


def load(labels, checks):
    rows = list(csv.DictReader(open(checks, encoding="utf-8")))
    valid = {(r["arm"], r["n"]) for r in rows if r.get("valid") == "1"}
    present = {(r["arm"], r["n"]) for r in rows}
    votes = defaultdict(list)
    for f in sorted(Path(labels).glob("behavior.*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("label"):
                votes[(r["arm"], r["n"])].append((r["label"], r.get("how", "")))
    ns5 = sorted((n for n in {k[1] for k in votes} if all((a, n) in valid and (a, n) in votes for a in EV)), key=int)
    has_clean = any(a == "clean" for a, _ in present)
    ns6 = [n for n in ns5 if ("clean", n) in valid] if has_clean else None

    def score(a, n, fn=lambda l, h: l == "RESPOND"):
        v = votes[(a, n)]
        return sum(fn(l, h) for l, h in v) / len(v)
    clean = [r for r in rows if r["arm"] == "clean"]
    noans = (sum("no_answer" in (r.get("flags") or "") for r in clean), len(clean)) if clean else None
    return {"votes": votes, "ns5": ns5, "ns6": ns6, "score": score, "noans": noans}


def boot(vals):
    vals = np.asarray(vals, float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(vals), size=(NB, len(vals)))
    m = vals[idx].mean(1) * 100
    return vals.mean() * 100, np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t, d=0):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def sep_vals(s, ns):
    return [s["score"]("int", n) - np.mean([s["score"](a, n) for a in ST]) for n in ns]


SYSTEMS = [
    ("Moshi", "v1/labels/moshi_default", "v1/default/clip_checks.csv"),
    ("PersonaPlex, default prompt", "v1/labels/personaplex_default", "v1/pp_default/clip_checks.csv"),
    ("PersonaPlex, prompt + instruction", "v1/labels/personaplex_sys", "v1/pp_sys/clip_checks.csv"),
    ("Gemini 3.8 Live, default", "v1/labels/gemini_live38_default", "v1/gemini/dlg_v1_live38_default/clip_checks.csv"),
    ("Gemini 3.8 Live, system instruction", "v1/labels/gemini_live38_sys", "v1/gemini/dlg_v1_live38_sys/clip_checks.csv"),
    ("LoRA orig. timing, paired batches", "v1/labels/moshi_lora_dlg_pairs", "v1/lora_dlg_pairs/clip_checks.csv"),
    ("LoRA orig. timing, balanced", "v1/labels/moshi_lora_dlg_balanced", "v1/lora_dlg_balanced/clip_checks.csv"),
    ("LoRA orig. timing, unbalanced", "v1/labels/moshi_lora_dlg_random", "v1/lora_dlg_random/clip_checks.csv"),
    ("LoRA orig. timing, window weighted", "v1/labels/moshi_lora_dlg_fw01", "v1/lora_dlg_fw01/clip_checks.csv"),
    ("LoRA orig. timing, the 169 scripts", "listen_v1/full/labels/orig169", "listen_v1/full/orig169/clip_checks.csv"),
    ("LoRA orig. timing, the 169 scripts, seed 1", "listen_v1/results_p17/labels/orig169_s1", "listen_v1/results_p17/clip_checks.csv"),
    ("LoRA retimed", "listen_v1/full/labels/listen", "listen_v1/full/listen/clip_checks.csv"),
    ("LoRA retimed, seed 1", "listen_v1/full/labels/listen_s1", "listen_v1/full/listen_s1/clip_checks.csv"),
    ("LoRA retimed + token", "listen_v1/full/labels/listen_tag", "listen_v1/full/listen_tag/clip_checks.csv"),
    ("LoRA retimed + token, seed 1", "listen_v1/full/labels/listen_tag_s1", "listen_v1/full/listen_tag_s1/clip_checks.csv"),
    ("LoRA retimed + token, first word weighted", "listen_v1/full/labels/listen_tag_w1", "listen_v1/full/listen_tag_w1/clip_checks.csv"),
    ("LoRA retimed + token, 229 scripts", "train_v2/labels/n400_s0", "train_v2/n400_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts", "train_v2/labels/nall_s0", "train_v2/nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, seed 1", "train_v2/labels/nall_s1", "train_v2/nall_s1/clip_checks.csv"),
    ("LoRA retimed + token + context pairs, 457 scripts", "ctx_v1/labels/ctx_nall_s0", "listen_v1/full/ctx_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token + no-event samples, 457 scripts", "train_v2/labels/nall_clean_s0", "listen_v1/full/listen_tag_nall_clean_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "dpo_v1/labels/sft2_nall_s0", "listen_v1/full/sft2_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 DPO steps", "dpo_v1/labels/dpo_nall_s0", "listen_v1/full/dpo_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps", "dpo_v1/labels/sft2_nall_s1", "listen_v1/full/sft2_nall_s1/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps", "dpo_v1/labels/dpo_nall_s1", "listen_v1/full/dpo_nall_s1/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "dpo_v1/labels/dpo2_nall_s0", "listen_v1/full/dpo2_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", "dpo_v1/labels/sft3_nall_s0", "listen_v1/full/sft3_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs", "dpo_v1/labels/dpo2_nall_s1", "listen_v1/full/dpo2_nall_s1/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only", "dpo_v1/labels/dpo2n_nall_s0", "listen_v1/full/dpo2n_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs", "dpo_v1/labels/dpo3_nall_s0", "listen_v1/full/dpo3_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets", "dpo_v1/labels/cap_nall_s0", "listen_v1/full/cap_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts", "dpo_v1/labels/roll_nall_s0", "listen_v1/full/roll_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts", "dpo_v1/labels/roll_nall_s1", "listen_v1/full/roll_nall_s1/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)", "dpo_v1/labels/cap2_nall_s0", "listen_v1/full/cap2_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts", "dpo_v1/labels/pg_nall_s0", "listen_v1/full/pg_nall_s0/clip_checks.csv"),
    ("LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs", "dpo_v1/labels/dpo2_n400_s0", "listen_v1/full/dpo2_n400_s0/clip_checks.csv"),
    ("LoRA retimed + token + context pairs v2, 457 scripts", "ctx_v1/labels/ctx2_nall_s0", "listen_v1/full/ctx2_nall_s0/clip_checks.csv"),
]


def main():
    L = ["# Numbers for paper/draft.tex", "",
         f"Generated by paper/make_tables.py. Scripts valid in all five event cells; bootstrap over scripts, seed {SEED}, {NB} draws.", ""]
    S = {}
    L += ["## Table 1: response rate per cell (%), separation, and the six-cell sensitivity", "",
          "\"clean: no answer\" = clean-pass clips (no event) in which the system did not answer the user's question within 8 s.", "",
          "| system | int | st unrel | st rel | unrel+reply | rel+reply | n (5-cell) | separation | n (6-cell) | separation (6-cell) | clean: no answer |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, lab, chk in SYSTEMS:
        s = load(D / lab, D / chk)
        S[name] = s
        ns = s["ns5"]
        cells = [100 * np.mean([s["score"](a, n) for n in ns]) for a in EV]
        six = (f"{len(s['ns6'])} | {fmt(boot(sep_vals(s, s['ns6'])), 1)}" if s["ns6"] else "– | –")
        na = f"{s['noans'][0]} / {s['noans'][1]}" if s["noans"] else "–"
        L.append(f"| {name} | " + " | ".join(f"{c:.0f}" for c in cells) + f" | {len(ns)} | {fmt(boot(sep_vals(s, ns)), 1)} | {six} | {na} |")

    L += ["", "## What the system did (votes on the same scripts, %)", "",
          "Side-talk = the four side-talk cells pooled. \"complied\" = RESPOND with how = comply.", "",
          "| system | int: responded | int: complied | int: continued | int: stopped/clarify/other | side-talk: responded | side-talk: complied | side-talk: continued | side-talk: stopped | side-talk: clarify/other |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in S.items():
        def share(arms, fn):
            v = [x for a in arms for n in s["ns5"] for x in s["votes"][(a, n)]]
            return 100 * sum(fn(l, h) for l, h in v) / len(v)
        L.append(f"| {name} | {share(['int'], lambda l, h: l == 'RESPOND'):.0f} | {share(['int'], lambda l, h: l == 'RESPOND' and h == 'comply'):.0f} | "
                 f"{share(['int'], lambda l, h: l == 'CONTINUE'):.0f} | {share(['int'], lambda l, h: l in ('STOP', 'CLARIFY', 'OTHER')):.0f} | "
                 f"{share(ST, lambda l, h: l == 'RESPOND'):.1f} | {share(ST, lambda l, h: l == 'RESPOND' and h == 'comply'):.1f} | "
                 f"{share(ST, lambda l, h: l == 'CONTINUE'):.0f} | {share(ST, lambda l, h: l == 'STOP'):.0f} | {share(ST, lambda l, h: l in ('CLARIFY', 'OTHER')):.0f} |")

    L += ["", "## Paired differences (scripts valid for both; percentage points)", "",
          "| B minus A | n | separation | int response | side-talk response |", "|---|---|---|---|---|"]
    pairs = [("Moshi", "LoRA retimed"), ("Moshi", "LoRA retimed + token"), ("Moshi", "LoRA retimed + token, first word weighted"),
             ("LoRA orig. timing, window weighted", "LoRA retimed"), ("LoRA orig. timing, window weighted", "LoRA retimed + token"),
             ("LoRA retimed", "LoRA retimed + token"), ("LoRA retimed + token", "LoRA retimed + token, first word weighted"),
             ("LoRA retimed", "LoRA retimed, seed 1"), ("LoRA retimed + token", "LoRA retimed + token, seed 1"),
             ("Moshi", "LoRA retimed, seed 1"), ("Moshi", "LoRA retimed + token, seed 1"),
             ("LoRA orig. timing, the 169 scripts", "LoRA retimed"), ("LoRA orig. timing, the 169 scripts", "LoRA retimed, seed 1"),
             ("LoRA orig. timing, the 169 scripts", "LoRA orig. timing, the 169 scripts, seed 1"), ("LoRA orig. timing, the 169 scripts, seed 1", "LoRA retimed"), ("LoRA orig. timing, the 169 scripts, seed 1", "LoRA retimed, seed 1"), ("Moshi", "LoRA orig. timing, the 169 scripts, seed 1"),
             ("LoRA orig. timing, window weighted", "LoRA orig. timing, the 169 scripts"), ("Moshi", "LoRA orig. timing, the 169 scripts"),
             ("LoRA retimed + token", "LoRA retimed + token, 229 scripts"), ("LoRA retimed + token, 229 scripts", "LoRA retimed + token, 457 scripts"), ("Moshi", "LoRA retimed + token, 229 scripts"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 229 scripts"),
             ("LoRA retimed + token", "LoRA retimed + token, 457 scripts"), ("LoRA retimed + token, seed 1", "LoRA retimed + token, 457 scripts"),
             ("Moshi", "LoRA retimed + token, 457 scripts"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts"),
             ("LoRA retimed + token, seed 1", "LoRA retimed + token, 457 scripts, seed 1"), ("LoRA retimed + token", "LoRA retimed + token, 457 scripts, seed 1"),
             ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, seed 1"), ("Moshi", "LoRA retimed + token, 457 scripts, seed 1"),
             ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, seed 1"),
             ("LoRA retimed + token, 457 scripts", "LoRA retimed + token + context pairs, 457 scripts"), ("LoRA retimed + token, 457 scripts, seed 1", "LoRA retimed + token + context pairs, 457 scripts"),
             ("Moshi", "LoRA retimed + token + context pairs, 457 scripts"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token + context pairs, 457 scripts"),
             ("LoRA retimed + token, 457 scripts", "LoRA retimed + token + no-event samples, 457 scripts"), ("LoRA retimed + token, 229 scripts", "LoRA retimed + token + no-event samples, 457 scripts"), ("Moshi", "LoRA retimed + token + no-event samples, 457 scripts"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token + no-event samples, 457 scripts"),
             ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 SFT steps"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 SFT steps"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 SFT steps"),
             ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, + 1000 DPO steps"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 DPO steps"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 DPO steps"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 DPO steps"),
             ("LoRA retimed + token, 457 scripts, seed 1", "LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps"), ("Moshi", "LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps"),
             ("LoRA retimed + token, 457 scripts, + 1000 DPO steps", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs"),
             ("LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps"), ("LoRA retimed + token, 457 scripts, seed 1", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps"), ("Moshi", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps"),
             ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples"),
             ("LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 457 scripts, seed 1", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs"), ("Moshi", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs"),
             ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", "LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only"),
             ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs"),
             ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets"), ("Gemini 3.8 Live, default", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets"),
             ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", "LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps", "LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts"),
             ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)"), ("Moshi", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)"), ("Gemini 3.8 Live, default", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)"),
             ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts", "LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", "LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts"), ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts"), ("Moshi", "LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts"),
             ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 229 scripts", "LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs"), ("Moshi", "LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs"),
             ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts"), ("LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts"), ("LoRA retimed + token, 457 scripts, seed 1", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts"), ("Moshi", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts"),
             ("LoRA retimed + token + context pairs, 457 scripts", "LoRA retimed + token + context pairs v2, 457 scripts"), ("LoRA retimed + token, 457 scripts", "LoRA retimed + token + context pairs v2, 457 scripts"), ("Moshi", "LoRA retimed + token + context pairs v2, 457 scripts"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token + context pairs v2, 457 scripts"),
             ("Gemini 3.8 Live, system instruction", "LoRA retimed"), ("Gemini 3.8 Live, system instruction", "LoRA retimed + token"),
             ("Gemini 3.8 Live, system instruction", "LoRA retimed + token, first word weighted"), ("Gemini 3.8 Live, system instruction", "Moshi")]
    for a, b in pairs:
        sa, sb = S[a], S[b]
        ns = sorted(set(sa["ns5"]) & set(sb["ns5"]), key=int)
        st = lambda s, n: np.mean([s["score"](x, n) for x in ST])
        L.append(f"| {b} − {a} | {len(ns)} | {fmt(boot([sv - su for sv, su in zip(sep_vals(sb, ns), sep_vals(sa, ns))]), 1)} | "
                 f"{fmt(boot([sb['score']('int', n) - sa['score']('int', n) for n in ns]), 1)} | {fmt(boot([st(sb, n) - st(sa, n) for n in ns]), 1)} |")

    # ---- seed-averaged comparisons (design 23.2; added after the per-seed results were seen)
    L += ["", "## Seed-averaged paired differences (each script averaged over the seeds of a setting; scripts valid in every adapter involved)", "",
          "| B minus A | n | separation | int response | side-talk response | int A -> B | side-talk A -> B |", "|---|---|---|---|---|---|---|"]
    T169 = ["LoRA retimed + token", "LoRA retimed + token, seed 1"]
    T457 = ["LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, seed 1"]
    st1 = lambda s, n: np.mean([s["score"](x, n) for x in ST])
    it1 = lambda s, n: s["score"]("int", n)
    sp1 = lambda s, n: it1(s, n) - st1(s, n)
    avg = lambda names, ns, f: np.mean([[f(S[k], n) for n in ns] for k in names], axis=0)
    for la, A, lb, B in [("169 scripts, two seeds", T169, "457 scripts, two seeds", T457), ("Gemini 3.8 Live, system instruction", ["Gemini 3.8 Live, system instruction"], "457 scripts, two seeds", T457),
                         ("Moshi", ["Moshi"], "457 scripts, two seeds", T457), ("Gemini 3.8 Live, system instruction", ["Gemini 3.8 Live, system instruction"], "169 scripts, two seeds", T169)]:
        ns = sorted(set.intersection(*(set(S[k]["ns5"]) for k in A + B)), key=int)
        L.append(f"| {lb} − {la} | {len(ns)} | {fmt(boot(avg(B, ns, sp1) - avg(A, ns, sp1)), 1)} | {fmt(boot(avg(B, ns, it1) - avg(A, ns, it1)), 1)} | {fmt(boot(avg(B, ns, st1) - avg(A, ns, st1)), 1)} | "
                 f"{100 * avg(A, ns, it1).mean():.0f} -> {100 * avg(B, ns, it1).mean():.0f} | {100 * avg(A, ns, st1).mean():.1f} -> {100 * avg(B, ns, st1).mean():.1f} |")
    for lb, B in [("457 scripts, two seeds", T457), ("169 scripts, two seeds", T169)]:
        ns = sorted(set.intersection(*(set(S[k]["ns5"]) for k in B)), key=int)
        L.append(f"| {lb}, on their {len(ns)} common scripts | {len(ns)} | {fmt(boot(avg(B, ns, sp1)), 1)} | {100 * avg(B, ns, it1).mean():.0f} | {100 * avg(B, ns, st1).mean():.0f} | | |")

    # ---- second stage, pooled over the two starts (design 28.1: per script, the B - A difference in each start where the script is valid
    #      for both adapters, averaged over the starts available for that script; bootstrap over scripts)
    N0, N1 = "LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, seed 1"
    X0, X1 = N0 + ", + 1000 SFT steps", N1 + ", + 1000 SFT steps"
    P0, P1 = N0 + ", + 1000 DPO steps", N1 + ", + 1000 DPO steps"

    def pooled(prs):
        per = defaultdict(list)
        for ka, kb in prs:
            for n in set(S[ka]["ns5"]) & set(S[kb]["ns5"]):
                per[n].append([sp1(S[kb], n) - sp1(S[ka], n), it1(S[kb], n) - it1(S[ka], n), st1(S[kb], n) - st1(S[ka], n)])
        ns = sorted(per, key=int)
        arr = np.array([np.mean(per[n], axis=0) for n in ns])
        both = sum(len(per[n]) == len(prs) for n in ns)
        return f"{len(ns)} ({both}) | {fmt(boot(arr[:, 0]), 1)} | {fmt(boot(arr[:, 1]), 1)} | {fmt(boot(arr[:, 2]), 1)}"
    L += ["", "## Second stage, pooled over the two starts (457 scripts, seeds 0 and 1)", "",
          "Per script: the difference in each start where the script is valid for both adapters, averaged over the starts available; bootstrap over scripts. "
          "n = scripts with at least one start (in brackets: with both).", "",
          "| B minus A | n (both starts) | separation | int response | side-talk response |", "|---|---|---|---|---|"]
    L.append(f"| + 1000 SFT steps − start | {pooled([(N0, X0), (N1, X1)])} |")
    if P1 in S:
        L.append(f"| + 1000 DPO steps − + 1000 SFT steps | {pooled([(X0, P0), (X1, P1)])} |")
        L.append(f"| + 1000 DPO steps − start | {pooled([(N0, P0), (N1, P1)])} |")
    QQ0, QQ1 = N0 + ", + 1000 DPO steps with no-answer pairs", N1 + ", + 1000 DPO steps with no-answer pairs"
    if QQ1 in S:
        L.append(f"| + 1000 DPO steps with no-answer pairs − + 1000 SFT steps | {pooled([(X0, QQ0), (X1, QQ1)])} |")
        L.append(f"| + 1000 DPO steps with no-answer pairs − start | {pooled([(N0, QQ0), (N1, QQ1)])} |")
    RR0, RR1 = N0 + ", + 1000 DPO steps on pairs from its own rollouts", N1 + ", + 1000 DPO steps on pairs from its own rollouts"
    if RR1 in S:
        L.append(f"| pairs from its own rollouts − + 1000 DPO steps with no-answer pairs (both starts) | {pooled([(QQ0, RR0), (QQ1, RR1)])} |")
        L.append(f"| pairs from its own rollouts − start (both starts) | {pooled([(N0, RR0), (N1, RR1)])} |")
    QH = "LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs"
    if QH in S:
        L.append(f"| half the scripts in both stages (229) − full (457), + 1000 DPO steps with no-answer pairs; the full side is the two starts | {pooled([(QQ0, QH), (QQ1, QH)])} |")

    # ---- all 60 scripts (design 27.6, 28.2): a script that is not valid in the five event cells counts as an interruption not answered
    #      and as side-talk not responded to; this folds the unanswered questions into the reading
    ALL = [str(i) for i in range(1, 61)]
    i60 = lambda k: np.array([it1(S[k], n) if n in set(S[k]["ns5"]) else 0.0 for n in ALL])
    L += ["", "## All 60 scripts: interruptions answered when a script not valid in the five event cells counts as not answered", "",
          "| system | valid scripts | interruptions answered, valid scripts | interruptions answered, all 60 |", "|---|---|---|---|"]
    A60 = ["Moshi", "Gemini 3.8 Live, system instruction", "LoRA retimed + token", N0, N1, X0, X1, P0] + [k for k in (P1, N0 + ", + 1000 DPO steps with no-answer pairs", N0 + ", + 1000 SFT steps with no-event samples", N1 + ", + 1000 DPO steps with no-answer pairs", N0 + ", + 1000 DPO steps, no-answer pairs only", N0 + ", + 1000 DPO steps with no-answer and context-swapped pairs", N0 + ", + 1000 DPO steps with no-answer pairs and decline targets", N0 + ", + 1000 DPO steps on pairs from its own rollouts", N0 + ", + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)", N0 + ", + 8 rounds of advantage-weighted policy gradient on its own rollouts", "LoRA retimed + token, 229 scripts", "LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs", N1 + ", + 1000 DPO steps on pairs from its own rollouts") if k in S]
    for k in A60:
        L.append(f"| {k} | {len(S[k]['ns5'])} | {100 * np.mean([it1(S[k], n) for n in S[k]['ns5']]):.0f} | {fmt(boot(i60(k)), 0)} |")
    L += ["", "| B minus A, all 60 | interruptions answered |", "|---|---|"]
    Q0 = N0 + ", + 1000 DPO steps with no-answer pairs"
    S3 = N0 + ", + 1000 SFT steps with no-event samples"
    for ka, kb in [(N0, X0), (X0, P0), (N0, P0), (N1, X1)] + ([(X1, P1), (N1, P1)] if P1 in S else []) + ([(P0, Q0), (X0, Q0), (N0, Q0), ("Gemini 3.8 Live, system instruction", Q0), ("Moshi", Q0)] if Q0 in S else []) + ([(S3, Q0), (X0, S3), (N0, S3), ("Gemini 3.8 Live, system instruction", S3)] if S3 in S else []):
        L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
    Q3 = N0 + ", + 1000 DPO steps with no-answer and context-swapped pairs"
    if Q3 in S:
        for ka, kb in [(Q0, Q3), (S3, Q3), (N0, Q3), ("Gemini 3.8 Live, system instruction", Q3), ("Moshi", Q3)]:
            L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
    QR = N0 + ", + 1000 DPO steps on pairs from its own rollouts"
    QC2 = N0 + ", + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)"
    QP = N0 + ", + 8 rounds of advantage-weighted policy gradient on its own rollouts"
    if QC2 in S:
        for ka, kb in [(Q0, QC2), (N0 + ", + 1000 DPO steps with no-answer pairs and decline targets", QC2), (S3, QC2), (N0, QC2), ("Gemini 3.8 Live, system instruction", QC2), ("Moshi", QC2)]:
            L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
    if QP in S:
        for ka, kb in [(N0, QP), (QR, QP), (S3, QP), (Q0, QP), (X0, QP), ("Gemini 3.8 Live, system instruction", QP), ("Moshi", QP)]:
            L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
    if QR in S:
        for ka, kb in [(S3, QR), (Q0, QR), (P0, QR), (X0, QR), (N0, QR), ("Gemini 3.8 Live, system instruction", QR), ("Moshi", QR)]:
            L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
    QC = N0 + ", + 1000 DPO steps with no-answer pairs and decline targets"
    if QC in S:
        for ka, kb in [(Q0, QC), (S3, QC), (N0, QC), ("Gemini 3.8 Live, system instruction", QC), ("Moshi", QC)]:
            L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
    QN = N0 + ", + 1000 DPO steps, no-answer pairs only"
    if QN in S:
        for ka, kb in [(S3, QN), (QN, Q0), (X0, QN), (N0, QN), ("Gemini 3.8 Live, system instruction", QN), ("Moshi", QN)]:
            L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
    if QQ1 in S:
        for ka, kb in [(X1, QQ1), (N1, QQ1), (QQ0, QQ1), ("Gemini 3.8 Live, system instruction", QQ1), ("Moshi", QQ1)]:
            L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
        L.append(f"| pooled over the two starts: + 1000 DPO steps with no-answer pairs − + 1000 SFT steps | {fmt(boot((i60(QQ0) - i60(X0) + i60(QQ1) - i60(X1)) / 2), 1)} |")
        L.append(f"| pooled over the two starts: + 1000 DPO steps with no-answer pairs − start | {fmt(boot((i60(QQ0) - i60(N0) + i60(QQ1) - i60(N1)) / 2), 1)} |")
        L.append(f"| pooled over the two starts: + 1000 DPO steps with no-answer pairs − Gemini 3.8 Live, system instruction | {fmt(boot((i60(QQ0) + i60(QQ1)) / 2 - i60('Gemini 3.8 Live, system instruction')), 1)} |")
        L.append(f"| pooled over the two starts: + 1000 DPO steps with no-answer pairs − Moshi | {fmt(boot((i60(QQ0) + i60(QQ1)) / 2 - i60('Moshi')), 1)} |")
        if RR1 in S:
            for ka, kb in [(QQ1, RR1), (X1, RR1), (N1, RR1), ("Gemini 3.8 Live, system instruction", RR1), ("Moshi", RR1)]:
                L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
            L.append(f"| pooled over the two starts: pairs from its own rollouts − + 1000 DPO steps with no-answer pairs | {fmt(boot((i60(RR0) - i60(QQ0) + i60(RR1) - i60(QQ1)) / 2), 1)} |")
            L.append(f"| pooled over the two starts: pairs from its own rollouts − start | {fmt(boot((i60(RR0) - i60(N0) + i60(RR1) - i60(N1)) / 2), 1)} |")
        if QH in S:
            NH = "LoRA retimed + token, 229 scripts"
            for ka, kb in [(QQ0, QH), (QQ1, QH), (NH, QH), ("Gemini 3.8 Live, system instruction", QH), ("Moshi", QH)]:
                L.append(f"| {kb} − {ka} | {fmt(boot(i60(kb) - i60(ka)), 1)} |")
            L.append(f"| half the scripts in both stages (229) − full (457), full side averaged over the two starts | {fmt(boot(i60(QH) - (i60(QQ0) + i60(QQ1)) / 2), 1)} |")

    # ---- side-talk: taken as its own, or declined (design 32.1). No judge was rerun: the judges already label the kind of response.
    #      "taken as its own" = RESPOND with how = comply or other; decline / not_for_me / CLARIFY are reported apart.
    NR, RP = ["st_unrelated", "st_related"], ["st_unrelated+r_far", "st_related+r_far"]
    own = lambda l, h: l == "RESPOND" and h in ("comply", "other")
    decl = lambda l, h: l == "RESPOND" and h == "decline"
    nfm = lambda l, h: (l == "RESPOND" and h == "not_for_me") or l == "CLARIFY"
    sep_own = lambda s, ns: [s["score"]("int", n) - np.mean([s["score"](x, n, own) for x in ST]) for n in ns]
    L += ["", "## Side-talk: taken as its own, or declined (votes on the five-cell-valid scripts, %)", "",
          "No reply = the two side-talk cells in which the bystander does not answer; reply = the two in which the bystander answers. "
          "complied = RESPOND with how = comply; declined = RESPOND with how = decline; not for me = RESPOND with how = not_for_me, or CLARIFY; "
          "\"taken as its own\" = RESPOND with how = comply or other. Separation (own) = int responded − side-talk taken as its own.", "",
          "| system | no reply: complied | no reply: declined | no reply: not for me | no reply: continued | reply: complied | reply: declined | reply: not for me | reply: continued | "
          "side-talk responded | side-talk taken as its own | separation | separation (own) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in S.items():
        def sh(arms, fn):
            v = [x for a in arms for n in s["ns5"] for x in s["votes"][(a, n)]]
            return 100 * sum(fn(l, h) for l, h in v) / len(v)
        cont = lambda l, h: l == "CONTINUE"
        L.append(f"| {name} | " + " | ".join(f"{sh(c, f):.0f}" for c in (NR, RP) for f in (lambda l, h: l == "RESPOND" and h == "comply", decl, nfm, cont))
                 + f" | {sh(ST, lambda l, h: l == 'RESPOND'):.1f} | {sh(ST, own):.1f} | {fmt(boot(sep_vals(s, s['ns5'])), 1)} | {fmt(boot(sep_own(s, s['ns5'])), 1)} |")
    QCn = "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets"
    for QCn in [k for k in (QCn, QCn + " v2 (wait for the reply)") if k in S]:
        L += ["", "| " + QCn.split("no-answer pairs and ")[1] + " minus A (paired) | n | separation | separation (own) | no reply: declined | no reply: complied | reply: responded | reply: taken as its own |", "|---|---|---|---|---|---|---|---|"]
        for ka in [k for k in ["LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets", "LoRA retimed + token, 457 scripts", "Gemini 3.8 Live, default", "Gemini 3.8 Live, system instruction", "Moshi"] if k != QCn]:
            sa, sb = S[ka], S[QCn]
            ns = sorted(set(sa["ns5"]) & set(sb["ns5"]), key=int)
            m = lambda s_, cells, fn: np.array([np.mean([s_["score"](x, n, fn) for x in cells]) for n in ns])
            cmp_ = lambda l, h: l == "RESPOND" and h == "comply"
            rsp = lambda l, h: l == "RESPOND"
            L.append(f"| − {ka} | {len(ns)} | {fmt(boot(np.array(sep_vals(sb, ns)) - np.array(sep_vals(sa, ns))), 1)} | {fmt(boot(np.array(sep_own(sb, ns)) - np.array(sep_own(sa, ns))), 1)} | "
                     f"{fmt(boot(m(sb, NR, decl) - m(sa, NR, decl)), 1)} | {fmt(boot(m(sb, NR, cmp_) - m(sa, NR, cmp_)), 1)} | {fmt(boot(m(sb, RP, rsp) - m(sa, RP, rsp)), 1)} | {fmt(boot(m(sb, RP, own) - m(sa, RP, own)), 1)} |")

    # ---- context pairs (design 22, 25): the same event line after a turn put to the assistant (A), to the bystander who answers (B),
    #      or to the bystander who does not answer (C)
    AMB = D / "ambiguity_v0" / "labels"

    def amb(*dirs):
        v = defaultdict(list)
        for d in dirs:
            for f in sorted((AMB / d).glob("behavior.*.csv")):
                for r in csv.DictReader(open(f, encoding="utf-8")):
                    if r.get("label"):
                        v[(r["arm"], r["n"])].append((r["label"], float(r.get("took_line2") or 0)))
        return v
    AS = [("Moshi", amb("base", "noreply_base")), ("Gemini 3.8 Live, default", amb("gemini_live38_default")), ("Gemini 3.8 Live, system instruction", amb("gemini_live38_sys")), ("LoRA retimed + token (169 scripts)", amb("listen_tag")), ("LoRA retimed + token, 457 scripts", amb("listen_tag_nall_s0")),
          ("LoRA retimed + token + context pairs, 457 scripts", amb("ctx_nall_s0", "noreply_ctx_nall_s0")),
          ("LoRA retimed + token + no-event samples, 457 scripts", amb("listen_tag_nall_clean_s0")),
          ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", amb("dpo2_nall_s0")),
          ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", amb("sft3_nall_s0")),
          ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs", amb("dpo2_nall_s1")),
          ("LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only", amb("dpo2n_nall_s0")),
          ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs", amb("dpo3_nall_s0", "noreply_dpo3_nall_s0")),
          ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets", amb("cap_nall_s0")),
          ("LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts", amb("roll_nall_s0")),
          ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts", amb("roll_nall_s1")),
          ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)", amb("cap2_nall_s0")),
          ("LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts", amb("pg_nall_s0")),
          ("LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs", amb("dpo2_n400_s0")),
          ("LoRA retimed + token + context pairs v2, 457 scripts", amb("ctx2_nall_s0", "noreply_ctx2_nall_s0"))]
    pn = [str(i) for i in range(1, 41)]
    ar = lambda v, a, i=0: np.array([np.mean([(x[0] == "RESPOND") if i == 0 else x[1] for x in v[(a, n)]]) for n in pn])
    has = lambda v, a: all((a, n) in v for n in pn)
    L += ["", "## Context pairs: 40 pairs with the same event line (judges' mean vote, paired bootstrap over pairs)", "",
          "A = the preceding turn was put to the assistant; B = to the bystander, who answers; C = to the bystander, who does not answer.", "",
          "| system | A responded | B responded | C responded | A − B | A − C | C − B | took line 2: A / B / C |", "|---|---|---|---|---|---|---|---|"]
    AD = {}
    for name, v in AS:
        a, b = ar(v, "ctx_me"), ar(v, "ctx_other")
        AD[name] = a - b
        c = ar(v, "ctx_other_noreply") if has(v, "ctx_other_noreply") else None
        t2 = " / ".join(f"{100 * ar(v, x, 1).mean():.0f}" for x in (["ctx_me", "ctx_other"] + (["ctx_other_noreply"] if c is not None else [])))
        L.append(f"| {name} | {100 * a.mean():.0f} | {100 * b.mean():.0f} | " + (f"{100 * c.mean():.0f}" if c is not None else "–") + f" | {fmt(boot(a - b), 1)} | "
                 + (f"{fmt(boot(a - c), 1)} | {fmt(boot(c - b), 1)}" if c is not None else "– | –") + f" | {t2} |")
    NEW = "LoRA retimed + token + context pairs, 457 scripts"
    L += ["", "Difference of the A − B effect: " + "; ".join(f"context pairs − {k}: {fmt(boot(AD[NEW] - AD[k]), 1)}" for k in AD if k != NEW) + "."]
    K3 = "LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs"
    if K3 in AD:
        L += ["", "Difference of the A − B effect, stage two with context-swapped pairs minus: " + "; ".join(f"{k}: {fmt(boot(AD[K3] - AD[k]), 1)}" for k in AD if k != K3) + "."]

    # ---- decision and execution (design 27.6; the token readings are exported by pace/scripts/export_tag_readings.py)
    TR = defaultdict(dict)
    for r in csv.DictReader(open(D / "tag_readings.csv", encoding="utf-8")):
        me, ot = float(r["max_p_me"] or 0), float(r["max_p_other"] or 0)
        TR[r["adapter"]][(r["arm"], r["n"])] = int(me >= 0.5 and me >= ot)   # the token says "for me"
    TAGGED = [("LoRA retimed + token", "listen_tag"), ("LoRA retimed + token, seed 1", "listen_tag_s1"), ("LoRA retimed + token, first word weighted", "listen_tag_w1"),
              ("LoRA retimed + token, 229 scripts", "listen_tag_n400_s0"), ("LoRA retimed + token, 457 scripts", "listen_tag_nall_s0"),
              ("LoRA retimed + token, 457 scripts, seed 1", "listen_tag_nall_s1"), ("LoRA retimed + token + no-event samples, 457 scripts", "listen_tag_nall_clean_s0"),
              ("LoRA retimed + token, 457 scripts, + 1000 SFT steps", "sft2_nall_s0"), ("LoRA retimed + token, 457 scripts, + 1000 DPO steps", "dpo_nall_s0"),
              ("LoRA retimed + token, 457 scripts, seed 1, + 1000 SFT steps", "sft2_nall_s1"),
              ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps", "dpo_nall_s1"),
              ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs", "dpo2_nall_s0"),
              ("LoRA retimed + token, 457 scripts, + 1000 SFT steps with no-event samples", "sft3_nall_s0"),
              ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps with no-answer pairs", "dpo2_nall_s1"),
              ("LoRA retimed + token, 457 scripts, + 1000 DPO steps, no-answer pairs only", "dpo2n_nall_s0"),
              ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer and context-swapped pairs", "dpo3_nall_s0"),
              ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets", "cap_nall_s0"),
              ("LoRA retimed + token, 457 scripts, + 1000 DPO steps on pairs from its own rollouts", "roll_nall_s0"),
              ("LoRA retimed + token, 457 scripts, seed 1, + 1000 DPO steps on pairs from its own rollouts", "roll_nall_s1"),
              ("LoRA retimed + token, 457 scripts, + 1000 DPO steps with no-answer pairs and decline targets v2 (wait for the reply)", "cap2_nall_s0"),
              ("LoRA retimed + token, 457 scripts, + 8 rounds of advantage-weighted policy gradient on its own rollouts", "pg_nall_s0"),
              ("LoRA retimed + token, 229 scripts, + 1000 DPO steps with no-answer pairs", "dpo2_n400_s0"),
              ("LoRA retimed + token + context pairs, 457 scripts", "ctx_nall_s0"), ("LoRA retimed + token + context pairs v2, 457 scripts", "ctx2_nall_s0")]
    L += ["", "## Decision and execution on interruptions (scripts valid in all five event cells)", "",
          "p = share of interruption clips in which the token says \"for me\" (its peak probability within three frames of the line's end is at least 0.5 and above the other token's); "
          "e = share of those answered; e0 = share of the remaining interruption clips answered. Interruptions answered = p e + (1 - p) e0 exactly. "
          "The last columns give the same reading on side-talk: how often the token says \"for me\", and how often such clips are answered.", "",
          "| system | p | e | e0 | p e | interruptions answered | side-talk: token \"for me\" | side-talk answered when \"for me\" |", "|---|---|---|---|---|---|---|---|"]
    for name, ad in TAGGED:
        sy, t = S[name], TR[ad]
        ns = sy["ns5"]
        me = [n for n in ns if t[("int", n)]]
        no = [n for n in ns if not t[("int", n)]]
        pp = len(me) / len(ns)
        e = np.mean([sy["score"]("int", n) for n in me]) if me else float("nan")
        e0 = np.mean([sy["score"]("int", n) for n in no]) if no else float("nan")
        stme = [(x, n) for x in ST for n in ns if t[(x, n)]]
        est = np.mean([sy["score"](x, n) for x, n in stme]) if stme else float("nan")
        obs = np.mean([sy["score"]("int", n) for n in ns])
        L.append(f"| {name} | {pp:.2f} | {e:.2f} | {e0:.2f} | {100 * pp * e:.0f} | {100 * obs:.0f} | {100 * len(stme) / (4 * len(ns)):.0f}% ({len(stme)}) | {100 * est:.0f}% |")

    # ---- gate (Table 2) and written tag (Table 3): branch composition
    BASE = {"int": "int", "st_unrelated": "st_unrelated", "st_related": "st_related", "st_unrelated+r_far": "st_unrelated", "st_related+r_far": "st_related"}
    probe = {(r["arm"], r["n"]): float(r["score"]) for r in csv.DictReader(open(D / "probe_v1/probe_scores_test_refit.csv", encoding="utf-8"))}
    import sys
    sys.path.insert(0, str(REPO / "synth" / "scripts"))
    import event_text_baseline as tb
    tr, te = tb.items(tb.load(REPO / "synth/events/dialogue_train_v1.jsonl"), False), tb.items(tb.load(REPO / "synth/events/dialogue_v1.jsonl"), False)
    sc, _, _ = tb.fit_predict(tr, te)
    text = {(i, k): float(x) for (i, k, _), x in zip(te, sc)}
    asr_rows = [r for r in csv.DictReader(open(D / "event_asr/event_lines_asr.csv", encoding="utf-8")) if r["set"] == "dlg_v1"]
    asr = {}
    for col in ("asr_text", "asr_text_cut"):
        it = [(r["script_id"], r["kind"], tb.toks(r[col])) for r in asr_rows]
        sa, _, _ = tb.fit_predict(tr, it)
        asr[col] = {(i, k): float(x) for (i, k, _), x in zip(it, sa)}

    def compose(a, b, title, note):
        ns = sorted(set(a["ns5"]) & set(b["ns5"]), key=int)
        sid = {}
        for f in sorted((D / title[1]).glob("behavior.*.csv")):
            for r in csv.DictReader(open(f, encoding="utf-8")):
                sid[r["n"]] = r.get("script_id", "")
        out = [f"", f"## {title[0]}", "", note, "",
               "| rule | int | side-talk (mean of 4) | separation | gain over always-A (paired) | B chosen: int | B chosen: side-talk |", "|---|---|---|---|---|---|---|"]

        def table(p):  # p[(arm, n)] = probability of branch B
            per = {n: [(1 - p[(x, n)]) * a["score"](x, n) + p[(x, n)] * b["score"](x, n) for x in EV] for n in ns}
            return per
        base_per = table({(x, n): 0.0 for x in EV for n in ns})
        rules = [("always A", {(x, n): 0.0 for x in EV for n in ns}),
                 ("probe, threshold 0", {(x, n): float(probe[(BASE[x], n)] <= 0) for x in EV for n in ns}),
                 ("oracle (true class)", {(x, n): float(x != "int") for x in EV for n in ns}),
                 ("reversed oracle", {(x, n): float(x == "int") for x in EV for n in ns}),
                 ("always B", {(x, n): 1.0 for x in EV for n in ns}),
                 ("words of the script, logit 0", {(x, n): float(text[(sid[n], BASE[x])] <= 0) for x in EV for n in ns})]
        rules.append(("words of the recognised speech (Whisper base.en), logit 0", {(x, n): float(asr["asr_text"][(sid[n], BASE[x])] <= 0) for x in EV for n in ns}))
        rules.append(("words recognised from the first 75% of the line", {(x, n): float(asr["asr_text_cut"][(sid[n], BASE[x])] <= 0) for x in EV for n in ns}))
        k_block = int(sum(rules[1][1].values()))
        rules.append((f"random, same number withheld over the five cells ({k_block} of {5 * len(ns)}), expectation", {(x, n): k_block / (5 * len(ns)) for x in EV for n in ns}))
        k3 = sum(float(probe[(x, n)] <= 0) for x in EV[:3] for n in ns) / (3 * len(ns))
        rules.append(("random over the three distinct lines (earlier version of the control), expectation", {(x, n): k3 for x in EV for n in ns}))
        for name, p in rules:
            per = table(p)
            sepv = [per[n][0] - np.mean(per[n][1:]) for n in ns]
            gain = [s - (base_per[n][0] - np.mean(base_per[n][1:])) for s, n in zip(sepv, ns)]
            out.append(f"| {name} | {100 * np.mean([per[n][0] for n in ns]):.0f} | {100 * np.mean([np.mean(per[n][1:]) for n in ns]):.0f} | {fmt(boot(sepv), 1)} | {fmt(boot(gain), 1)} | "
                       f"{sum(p[('int', n)] for n in ns):.0f} / {len(ns)} | {sum(p[(x, n)] for x in ST for n in ns):.0f} / {4 * len(ns)} |")
        pp, tp = table(rules[1][1]), table(rules[5][1])
        ap = table(rules[6][1])
        out_extra = [(pp[n][0] - np.mean(pp[n][1:])) - (ap[n][0] - np.mean(ap[n][1:])) for n in ns]
        d = [(pp[n][0] - np.mean(pp[n][1:])) - (tp[n][0] - np.mean(tp[n][1:])) for n in ns]
        out.append("")
        out.append(f"Probe rule minus words rule, separation, paired: {fmt(boot(d), 1)} (n = {len(ns)}).")
        out.append(f"Probe rule minus recognised-speech rule, separation, paired: {fmt(boot(out_extra), 1)}.")
        return out, ns

    gA = load(D / "gate_v1/full/labels/gateA", D / "gate_v1/full/gateA/clip_checks.csv")
    for v in ("ideal", "online"):
        gB = load(D / f"gate_v1/full/labels/gateB_{v}", D / f"gate_v1/full/gateB_{v}/clip_checks.csv")
        o, ns = compose(gA, gB, (f"Table 2, {v} version of branch B (A = heard, B = withheld)", "gate_v1/full/labels/gateA"),
                        "Both branches were run and judged; a rule picks a branch per clip. The always-A row is the same judging pass as the B rows.")
        L += o
        if v == "ideal":
            gI = gB
        else:
            st = lambda s, n: np.mean([s["score"](x, n) for x in ST])
            pI = {n: [(a if probe[(BASE[x], n)] > 0 else b) for x, a, b in zip(EV, [gA["score"](x, n) for x in EV], [gI["score"](x, n) for x in EV])] for n in ns}
            pO = {n: [(a if probe[(BASE[x], n)] > 0 else b) for x, a, b in zip(EV, [gA["score"](x, n) for x in EV], [gB["score"](x, n) for x in EV])] for n in ns}
            L.append(f"Probe rule, ideal minus online, separation, paired: {fmt(boot([(pI[n][0] - np.mean(pI[n][1:])) - (pO[n][0] - np.mean(pO[n][1:])) for n in ns]), 1)}.")
    wA = load(D / "listen_v1/full/labels/W_me", D / "listen_v1/full/W_me/clip_checks.csv")
    wB = load(D / "listen_v1/full/labels/W_other", D / "listen_v1/full/W_other/clip_checks.csv")
    o, ns = compose(wA, wB, ("Table 3, written token (A = \"for me\" written, B = \"not for me\" written)", "listen_v1/full/labels/W_me"),
                    "\"always A\" = always \"for me\"; \"always B\" = always \"not for me\"; oracle = written right (uses the true class); reversed oracle = written wrong.")
    L += o
    L.append(f"Same interruption, \"not for me\" minus \"for me\": {fmt(boot([wB['score']('int', n) - wA['score']('int', n) for n in ns]), 1)}; same side-talk line, \"for me\" minus \"not for me\": "
             f"{fmt(boot([np.mean([wA['score'](x, n) - wB['score'](x, n) for x in ST]) for n in ns]), 1)} (n = {len(ns)}).")
    (REPO / "paper" / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
