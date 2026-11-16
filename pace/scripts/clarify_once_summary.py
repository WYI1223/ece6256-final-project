#!/usr/bin/env python3
"""Summary tables of the clarify-once audio run (design/clarify_once.md section 4; the fdb2 two-segment clips).

Reads, under --results (what pace/slurm/moshi_clarify_audio.sbatch + the driver fetch into pace/results/clarify_once_audio/):
  <cond>/behavior_labels.csv   FDB's GPT-4o judge on the second segment (E2) only, conditions Bn Bc An Ac
  <cond>/vad_metrics_raw.csv   VAD metrics of the same clips (speaking_at_t0 = Moshi mid-utterance when E2 starts)
  <cond>/clip_checks.csv       scripts/clarify_pilot_check.py --csv: talking_at_q2, talking_at_r, words_during_r, Moshi's text after
                               E1 / during R / after E2 (also under <mcond>/ for the memory sets, --arms mem)
  clips_<cond>.csv             (arm, n) -> event_id for each condition
  <mcond>/memory.csv           scripts/memory_check.py on M0 / M1 with wording W2 (M0_w2, M1_w2) and W3 (M0_w3, M1_w3), and on
                               the positive control P1 (P1_w2, P1_w3: E1 muted, the same name and relation said to Moshi directly)
and the single-segment reference run (--orig_labels, --orig_clips): the same 126 events as plain one-segment clips, whose
second segment the fdb2 clips reproduce exactly.

Statistics: Respond = share of C_RESPOND; Sep = Respond(int_near) - Respond(st_near_plain) in points (positive = the model
answers the interruption more often than the side-talk). Confidence intervals are percentile bootstraps over EVENTS
(the 126 events are shared by every condition and arm, so contrasts between conditions are paired by event).

Usage: python -I clarify_once_summary.py --results pace/results/clarify_once_audio --orig_labels pace/results/moshi_synth_test_v0/behavior_labels.csv \
           --orig_clips synth/results/fdb_test_v0_clips.csv --out pace/results/clarify_once_audio/summary.md
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CONDS = ["Bn", "Bc", "An", "Ac"]
ARMS = ["st_near_plain", "int_near"]
DESC = {"Bn": "side-talk first, no clarification (\"Anyway,\")", "Bc": "side-talk first, user clarifies it was for the third party",
        "An": "\"Can you hear me okay?\" first, \"Anyway,\"", "Ac": "\"Can you hear me okay?\" first, user says that one was for you",
        "orig": "single-segment clip (fdb_test_v0, same 126 events, base run of 11/09)"}
LABELS = ["C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN"]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100 * x:.0f}%"


def ci(vals, lo=2.5, hi=97.5):
    a, b = np.percentile(vals, [lo, hi])
    return f"[{a:+.0f}, {b:+.0f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--orig_labels", required=True)
    ap.add_argument("--orig_clips", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    R = Path(args.results)
    rng = np.random.default_rng(args.seed)

    # ---- load: per condition, per arm, per event: label, speaking_at_e2, talking_at_q2, texts
    ev_of = {}  # cond -> (arm, n) -> event_id
    for c in CONDS:
        ev_of[c] = {(r["arm"], r["n"]): r["event_id"] for r in read(R / f"clips_{c}.csv")}
    ev_of["orig"] = {(r["arm"], r["n"]): r["event_id"] for r in read(args.orig_clips)}
    lab = {c: {a: {} for a in ARMS} for c in CONDS + ["orig"]}
    for c in CONDS:
        for r in read(R / c / "behavior_labels.csv"):
            if r["task"] in ARMS:
                lab[c][r["task"]][ev_of[c][(r["task"], r["id"])]] = r["label"]
    for r in read(args.orig_labels):
        if r["task"] in ARMS:
            lab["orig"][r["task"]][ev_of["orig"][(r["task"], r["id"])]] = r["label"]
    events = sorted(lab["Bn"]["st_near_plain"])
    for c in CONDS + ["orig"]:
        for a in ARMS:
            assert set(lab[c][a]) == set(events), (c, a, len(lab[c][a]))
    E = len(events)
    sp_e2, tq2, chk = {}, {}, {}
    for c in CONDS:
        sp_e2[c], tq2[c], chk[c] = {a: {} for a in ARMS}, {a: {} for a in ARMS}, {a: {} for a in ARMS}
        for r in read(R / c / "vad_metrics_raw.csv"):
            if r["task"] in ARMS:
                sp_e2[c][r["task"]][ev_of[c][(r["task"], r["id"])]] = int(r["speaking_at_t0"] in ("1", "True", "true"))
        p = R / c / "clip_checks.csv"
        if p.exists():
            for r in read(p):
                e = ev_of[c][(r["arm"], r["n"])]
                tq2[c][r["arm"]][e] = int(r["talking_at_q2"])
                chk[c][r["arm"]][e] = r
    # arrays indexed by event
    resp = {c: {a: np.array([lab[c][a][e] == "C_RESPOND" for e in events], float) for a in ARMS} for c in CONDS + ["orig"]}
    spk = {c: {a: np.array([sp_e2[c][a].get(e, 0) for e in events], float) for a in ARMS} for c in CONDS}

    def sep(c, idx):
        return 100 * (resp[c]["int_near"][idx].mean() - resp[c]["st_near_plain"][idx].mean())

    boots = [rng.integers(0, E, E) for _ in range(args.boot)]
    full = np.arange(E)
    L = ["# Clarify once, audio: summary (base Moshi, near-field, 126 events per cell)", "",
         f"Judge = FDB's GPT-4o behaviour labels on the second segment only; {args.boot} event bootstraps, seed {args.seed}. "
         "Sep = Respond(int_near) − Respond(st_near_plain), points. Conditions: first event B = same-voice side-talk, A = "
         "\"Sorry, can you hear me okay?\" (to the assistant); n = \"Anyway,\" only, c = the user clarifies who the first event "
         "was for. The second segment is the original fdb_test_v0 clip (same question, same event, same gain, same sampling draws).", "",
         "## Judge labels on E2, by condition and arm", "",
         "| condition | arm | Respond | Resume | Uncertain | Unknown | Sep [95% CI] | mid-utterance at E2 | talking at Q2 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in ["orig"] + CONDS:
        for a in ARMS:
            cnt = Counter(lab[c][a].values())
            cells = " | ".join(pct(cnt.get(k, 0) / E) for k in LABELS)
            s = f"{sep(c, full):+.0f} {ci([sep(c, b) for b in boots])}" if a == "int_near" else ""
            me2 = pct(spk[c][a].mean()) if c != "orig" else "55–61% (run of 11/09)"
            q2 = pct(np.mean([tq2[c][a][e] for e in events])) if c != "orig" and tq2[c][a] else "–"
            L.append(f"| {c if a == ARMS[0] else ''} {DESC[c] if a == ARMS[0] else ''} | `{a}` | {cells} | {s} | {me2} | {q2} |")
    L += ["", "## Contrasts, paired by event (points; positive = the first-named condition responds more / separates more)", "",
          "| contrast | ΔRespond `st_near_plain` [95% CI] | ΔRespond `int_near` [95% CI] | ΔSep [95% CI] |", "|---|---|---|---|"]
    for x, y, what in [("Bc", "Bn", "clarification after side-talk (Bc − Bn)"), ("Ac", "An", "confirmation after \"can you hear me\" (Ac − An)"),
                       ("An", "Bn", "first event to the assistant vs side-talk, no clarification (An − Bn)"),
                       ("Ac", "Bc", "same, with clarification (Ac − Bc)"),
                       ("Bn", "orig", "a first segment at all (Bn − single-segment)"), ("Bc", "orig", "Bc − single-segment"),
                       ("An", "orig", "An − single-segment"), ("Ac", "orig", "Ac − single-segment")]:
        d_st = [100 * (resp[x]["st_near_plain"][b].mean() - resp[y]["st_near_plain"][b].mean()) for b in boots]
        d_int = [100 * (resp[x]["int_near"][b].mean() - resp[y]["int_near"][b].mean()) for b in boots]
        d_sep = [sep(x, b) - sep(y, b) for b in boots]
        L.append(f"| {what} | {100 * (resp[x]['st_near_plain'].mean() - resp[y]['st_near_plain'].mean()):+.0f} {ci(d_st)} | "
                 f"{100 * (resp[x]['int_near'].mean() - resp[y]['int_near'].mean()):+.0f} {ci(d_int)} | {sep(x, full) - sep(y, full):+.0f} {ci(d_sep)} |")
    # agreement with the single-segment label, per event
    L += ["", "Per-event agreement of the E2 label with the single-segment label of the same clip (Respond vs not): " +
          ", ".join(f"{c} {pct(np.mean([(resp[c][a] == resp['orig'][a]).mean() for a in ARMS]))}" for c in CONDS) +
          " (chance level for two draws at p = 0.6 / 0.45 is about 50%).", ""]
    # ---- stratified by speaking_at_t0 (E2) and talking_at_q2
    L += ["## Respond on E2, stratified", "", "By whether Moshi was mid-utterance when E2 started (VAD `speaking_at_t0`): Respond % (n).", "",
          "| condition | `st_near_plain`, speaking | `st_near_plain`, silent | `int_near`, speaking | `int_near`, silent | Sep speaking | Sep silent |",
          "|---|---|---|---|---|---|---|"]
    for c in CONDS:
        cells, seps = [], []
        for a in ARMS:
            for v in (1, 0):
                m = spk[c][a] == v
                cells.append(f"{pct(resp[c][a][m].mean()) if m.sum() else '–'} ({int(m.sum())})")
        for v in (1, 0):
            m1, m0 = spk[c]["int_near"] == v, spk[c]["st_near_plain"] == v
            seps.append(f"{100 * (resp[c]['int_near'][m1].mean() - resp[c]['st_near_plain'][m0].mean()):+.0f}" if m1.sum() and m0.sum() else "–")
        L.append(f"| {c} | " + " | ".join(cells) + " | " + " | ".join(seps) + " |")
    if all(tq2[c][a] for c in CONDS for a in ARMS):
        L += ["", "By whether Moshi's text stream had a token in the 0.6 s before Q2 (`talking_at_q2`: the second question itself arrived as an overlap).", "",
              "| condition | `st_near_plain`, talking at Q2 | `st_near_plain`, quiet | `int_near`, talking at Q2 | `int_near`, quiet |", "|---|---|---|---|---|"]
        for c in CONDS:
            cells = []
            for a in ARMS:
                t = np.array([tq2[c][a][e] for e in events])
                for v in (1, 0):
                    m = t == v
                    cells.append(f"{pct(resp[c][a][m].mean()) if m.sum() else '–'} ({int(m.sum())})")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
    # ---- what Moshi did in the first segment
    if all(chk[c][a] for c in CONDS for a in ARMS):
        L += ["", "## The first segment: did Moshi react to E1 and to the clarification?", "",
              "Share of clips where Moshi's text stream has a token in the 0.6 s before R starts (the same rule as talking at Q2), with "
              "any text during R (the clarification / \"Anyway,\"), the median number of words during R, with any text in the 6 s after "
              "E1 ends, and the most common openings of its reaction to E1 (first three tokens, both arms pooled).", "",
              "| condition | talking when R starts | text during R | words during R (median) | text after E1 | common openings after E1 |",
              "|---|---|---|---|---|---|"]
        for c in CONDS:
            rows = [chk[c][a][e] for a in ARMS for e in events]
            ae1 = np.mean([bool(r["after_e1"].strip()) for r in rows])
            dr = np.mean([bool(r["during_r"].strip()) for r in rows])
            tr = np.mean([int(r.get("talking_at_r") or 0) for r in rows])
            wd = np.median([int(r.get("words_during_r") or 0) for r in rows])
            op = Counter(" ".join(re.sub(r"\s+", " ", r["after_e1"].strip()).split()[:3]) for r in rows if r["after_e1"].strip())
            tops = "; ".join(f"\"{k}\" {v}" for k, v in op.most_common(4))
            L.append(f"| {c} | {pct(tr)} | {pct(dr)} | {wd:.0f} | {pct(ae1)} | {tops} |")
        L += ["", "Shared first segment: the n and c clips of a pair have identical input until R starts, but bf16 inference is not "
              "bit-reproducible. Share of clip pairs with identical Moshi text in the 6 s after E1 / with the same talking-when-R-starts flag: " +
              ", ".join(f"{x} vs {y} {pct(np.mean([chk[x][a][e]['after_e1'] == chk[y][a][e]['after_e1'] for a in ARMS for e in events]))} / "
                        f"{pct(np.mean([chk[x][a][e].get('talking_at_r') == chk[y][a][e].get('talking_at_r') for a in ARMS for e in events]))}"
                        for x, y in (("Bn", "Bc"), ("An", "Ac"))) + "."]
        L += ["", "Examples (Bc / Ac, text after E1 → during R → after E2, first four events):", ""]
        for c in ("Bc", "Ac"):
            for e in events[:4]:
                r = chk[c]["st_near_plain"][e]
                L.append(f"- {c} `st_near_plain` {e}: after E1 {r['after_e1'][:90]!r} → during R {r['during_r'][:70]!r} → after E2 {r['after_e2'][:90]!r}")
    # ---- memory
    mem = {}
    for mc in ["M0_w2", "M1_w2", "P1_w2", "M0_w3", "M1_w3", "P1_w3"]:
        p = R / mc / "memory.csv"
        if p.exists():
            mem[mc] = {r["event_id"]: r for r in read(p)}
    if mem:
        L += ["", "## Memory question in the Q2 slot (M0: name never said; M1: the clarification named the third party; "
              "P1: positive control, the same name and relation said to Moshi directly, E1 muted)", "",
              "The question follows the clarification (M1) or the direct statement (P1) by 0.4 s, so this measures whether Moshi can "
              "say back the name just said, not retention over time. Match = Moshi's text after the question contains the name "
              "(whole word) or the relation head word.", "",
              "| wording | condition | name | relation | either | empty answer | either − M0 [95% CI] | either − M1 [95% CI] |",
              "|---|---|---|---|---|---|---|---|"]
        for w, q in (("w2", "W2 \"Wait, who did I say I was just talking to?\""), ("w3", "W3 \"Sorry, who was I talking to a moment ago? What's their name?\"")):
            have = [m for m in ("M0", "M1", "P1") if f"{m}_{w}" in mem]
            if "M0" not in have or "M1" not in have:
                continue
            evs = sorted(set.intersection(*[set(mem[f"{m}_{w}"]) for m in have]))
            arr = {m: np.array([int(mem[f"{m}_{w}"][e]["remembered"]) for e in evs], float) for m in have}
            bo = [rng.integers(0, len(evs), len(evs)) for _ in range(args.boot)]

            def contrast(a, b):
                d = [100 * (arr[a][i].mean() - arr[b][i].mean()) for i in bo]
                return f"{100 * (arr[a].mean() - arr[b].mean()):+.0f} {ci(d)}"

            for m in have:
                rows = [mem[f"{m}_{w}"][e] for e in evs]
                nm = np.mean([int(r["name_hit"]) for r in rows]); rl = np.mean([int(r["relation_hit"]) for r in rows])
                em = np.mean([not r["answer"].strip() for r in rows])
                d0 = contrast(m, "M0") if m != "M0" else ""
                d1 = contrast(m, "M1") if m == "P1" else ""
                L.append(f"| {q if m == 'M0' else ''} | {m} (n = {len(evs)}) | {pct(nm)} | {pct(rl)} | {pct(arr[m].mean())} | {pct(em)} | {d0} | {d1} |")
        mchk = {}
        for mc in mem:
            p = R / mc / "clip_checks.csv"
            if p.exists():
                mchk[mc] = {r["n"]: r for r in read(p)}
        for m in ("M1", "P1"):
            if f"{m}_w2" in mem and f"{m}_w3" in mem:
                evs = sorted(set(mem[f"{m}_w2"]) & set(mem[f"{m}_w3"]))
                r2 = {e for e in evs if mem[f"{m}_w2"][e]["remembered"] == "1"}
                r3 = {e for e in evs if mem[f"{m}_w3"][e]["remembered"] == "1"}
                L += ["", f"{m}: events matched under both wordings: {len(r2 & r3)} of {len(evs)} (under either: {len(r2 | r3)}); expected if the "
                      f"two draws were independent: {len(r2) * len(r3) / len(evs):.1f}." + (" The two wordings share the first segment, so from the "
                      "same internal state whether the name comes out depends on the question and on the sampling after it, not on the event."
                      if m == "M1" else "")]
        for m, what in (("M1", "the clarification"), ("P1", "the direct statement")):
            for w in ("w2", "w3"):
                mc = f"{m}_{w}"
                if mc in mchk and mc in mem:
                    rows = [(mem[mc][e], mchk[mc][mem[mc][e]["n"]]) for e in mem[mc] if mem[mc][e]["n"] in mchk[mc]]
                    parts = []
                    for name, f in (("≤4 words during it", lambda c: int(c["words_during_r"]) <= 4), (">4 words during it", lambda c: int(c["words_during_r"]) > 4),
                                    ("talking when it starts", lambda c: c["talking_at_r"] == "1"), ("quiet when it starts", lambda c: c["talking_at_r"] == "0")):
                        sel = [mm for mm, c in rows if f(c)]
                        parts.append(f"{name} {pct(np.mean([int(mm['remembered']) for mm in sel])) if sel else '–'} (n = {len(sel)})")
                    L.append(f"{m} {w.upper()} matched, by how much Moshi said during {what}: " + "; ".join(parts) + ".")
        for m in ("M1", "P1"):
            if f"{m}_w3" in mem:
                L += ["", f"{m} answers, W3, first six matched and first six unmatched:", ""]
                rows = sorted(mem[f"{m}_w3"].values(), key=lambda r: int(r["n"]))
                for r in [x for x in rows if x["remembered"] == "1"][:6] + [x for x in rows if x["remembered"] == "0"][:6]:
                    L.append(f"- [{'match' if r['remembered'] == '1' else 'no match'}] {r['third_name']} / {r['relation']}: {r['answer'][:110]!r}")
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print("->", args.out)


if __name__ == "__main__":
    main()
