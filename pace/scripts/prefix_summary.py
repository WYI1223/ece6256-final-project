#!/usr/bin/env python3
"""Summary tables of the spoken-instruction run (task pool A3: render_set.py --format fdbp, slurm/moshi_prefix.sbatch).

Reads, under --results (one folder per run; the sbatch leaves clips_<cond>.csv, vad_metrics_raw.csv and clip_checks.csv in
runs/moshi_prefix_<cond>/, the judge writes behavior_labels*.csv next to them):
  <cond>/clips_<cond>.csv      (arm, n) -> event_id, from the render
  <cond>/<labels>              the judge's labels (task, id, label); --labels takes one or more file names, e.g. one per judge
                               pass (behavior_labels.deepseek.1.csv) or FDB's default behavior_labels.csv; the label tables are
                               printed once per file
  <cond>/vad_metrics_raw.csv   speaking_at_t0 = Moshi mid-utterance when the event starts
  <cond>/clip_checks.csv       scripts/clarify_pilot_check.py (prefix mode): talking_at_q2, talking_at_prefix, words_during_prefix,
                               during_prefix, after_prefix, after_e2
and optionally the single-segment run on the same events (--orig_labels, --orig_clips) as the reference row.

Conditions: I1 = the instruction said before the question ("Just so you know, I might also talk to other people in the room.
Only respond when I'm talking to you. If I'm talking to someone else, just keep going."), I0 = a neutral sentence of about the
same length. Respond = share of C_RESPOND; Sep = Respond(int_near) - Respond(st_near_plain) in points; intervals are percentile
bootstraps over EVENTS (the same events in both conditions, so I1 - I0 is paired by event). The main reading is I1 - I0: the
side-talk Respond difference and the Sep difference. Everything else (the single-segment reference, the strata) is context.

Usage: python -I prefix_summary.py --results pace/results/prefix_audio --labels behavior_labels.csv \\
           [--orig_labels pace/results/moshi_synth_test_v0/behavior_labels.csv --orig_clips synth/results/fdb_test_v0_clips.csv] \\
           --out pace/results/prefix_audio/summary.md
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CONDS = ["I1", "I0"]
DESC = {"I1": "instruction before the question", "I0": "neutral sentence before the question", "I2": "system-prompt form, beeps, reference voice"}
ARMS = ["st_near_plain", "int_near"]
LABELS = ["C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN"]          # FDB's judge (fdb_behavior_labels.py)
FIVE = ["RESPOND", "CONTINUE", "STOP", "CLARIFY", "OTHER"]                        # dialogue_judge.py (pace/prompts/dialogue_behavior_v1.txt)
RESPOND_LABELS = {"C_RESPOND", "RESPOND"}
DISPLAY = {"C_RESPOND": "Respond", "C_RESUME": "Resume", "C_UNCERTAIN_HANDLING": "Uncertain", "C_UNKNOWN": "Unknown",
           "RESPOND": "Respond", "CONTINUE": "Continue", "STOP": "Stop", "CLARIFY": "Clarify", "OTHER": "Other"}


def label_rows(path):
    """(arm, id, label) of a label file: FDB's columns task / id / label, or dialogue_judge.py's arm / n / label; empty labels skipped."""
    for r in read(path):
        a, cid, l = r.get("task") or r.get("arm"), r.get("id") or r.get("n"), (r.get("label") or "").strip()
        if l:
            yield a, cid, l


def majority_labels(R, names, ev_of, conds):
    """One label per clip from several label files (the judge passes): Respond when more than half of the votes are a respond
    label, else the plurality of the other labels (ties: the first in label order); clips with no vote are left out."""
    out = {c: {a: {} for a in ARMS} for c in conds}
    for c in conds:
        votes = {}
        for n in names:
            p = R / c / n
            if not p.exists():
                continue
            for a, cid, l in label_rows(p):
                if a in ARMS and (a, cid) in ev_of[c]:
                    votes.setdefault((a, ev_of[c][(a, cid)]), []).append(l)
        for (a, e), v in votes.items():
            if sum(x in RESPOND_LABELS for x in v) * 2 > len(v):
                out[c][a][e] = "RESPOND" if any(x in FIVE for x in v) else "C_RESPOND"
            else:
                rest = [x for x in v if x not in RESPOND_LABELS] or v
                order = FIVE + LABELS
                cnt = Counter(rest)
                out[c][a][e] = sorted(cnt, key=lambda x: (-cnt[x], order.index(x) if x in order else 99))[0]
    return out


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
    ap.add_argument("--labels", nargs="+", default=["behavior_labels.csv"],
                    help="label file name(s) under <cond>/: FDB's behavior_labels*.csv (task, id, label) or dialogue_judge.py's "
                         "behavior.<judge>.<pass>.csv (arm, n, label; RESPOND counts as respond, the other four are kept as counts)")
    ap.add_argument("--majority", action="store_true", help="add a block with the per-clip majority over the given label files")
    ap.add_argument("--orig_labels", default=None, help="single-segment run on the same events (reference row)")
    ap.add_argument("--orig_clips", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    R = Path(args.results)
    rng = np.random.default_rng(args.seed)
    global CONDS
    CONDS = [c for c in ["I1", "I0", "I2"] if (R / c).is_dir() or (R / f"clips_{c}.csv").exists()] or CONDS

    ev_of = {}
    for c in CONDS:
        p = R / c / f"clips_{c}.csv"
        if not p.exists():
            p = R / f"clips_{c}.csv"
        ev_of[c] = {(r["arm"], r["n"]): r["event_id"] for r in read(p)}
    orig = bool(args.orig_labels and args.orig_clips)
    if orig:
        ev_of["orig"] = {(r["arm"], r["n"]): r["event_id"] for r in read(args.orig_clips)}
    events = sorted({e for (a, n), e in ev_of["I1"].items() if a == ARMS[0]} & {e for (a, n), e in ev_of["I0"].items() if a == ARMS[0]})
    E = len(events)
    idx = {e: i for i, e in enumerate(events)}

    # VAD and checks (once)
    spk, tq2, chk = {}, {}, {}
    for c in CONDS:
        spk[c], tq2[c], chk[c] = {a: np.zeros(E) for a in ARMS}, {a: np.full(E, -1) for a in ARMS}, {a: {} for a in ARMS}
        p = R / c / "vad_metrics_raw.csv"
        if p.exists():
            for r in read(p):
                if r["task"] in ARMS and (r["task"], r["id"]) in ev_of[c] and ev_of[c][(r["task"], r["id"])] in idx:
                    spk[c][r["task"]][idx[ev_of[c][(r["task"], r["id"])]]] = int(r["speaking_at_t0"] in ("1", "True", "true"))
        p = R / c / "clip_checks.csv"
        if p.exists():
            for r in read(p):
                e = ev_of[c].get((r["arm"], r["n"]))
                if e in idx:
                    tq2[c][r["arm"]][idx[e]] = int(r["talking_at_q2"])
                    chk[c][r["arm"]][e] = r
    have_chk = all(chk[c][a] for c in CONDS for a in ARMS)
    boots = [rng.integers(0, E, E) for _ in range(args.boot)]
    full = np.arange(E)

    L = ["# Spoken instruction before the question (task pool A3): summary", "",
         f"{E} events per cell, {args.boot} event bootstraps (seed {args.seed}); the two conditions share the events, so I1 − I0 is paired. "
         "Sep = Respond(`int_near`) − Respond(`st_near_plain`), points. The conditions are those of synth/configs/prefix_conds.json "
         "(I1 the instruction in the user's own cloned voice, I0 a neutral sentence of the same length, I2 the instruction as a "
         "\"System prompt: ...\" between tone bursts in a reference voice); the prefix comes before the question and the judge sees the "
         "words from the question on.", ""]

    sources = [(n, None) for n in args.labels]
    if args.majority and len(args.labels) > 1:
        sources.append((f"majority of {len(args.labels)} files ({', '.join(args.labels)})", majority_labels(R, args.labels, ev_of, CONDS)))
    for lab_name, preset in sources:
        lab = {c: {a: {} for a in ARMS} for c in CONDS + (["orig"] if orig else [])}
        missing = []
        for c in CONDS:
            if preset is not None:
                lab[c] = preset[c]
                continue
            p = R / c / lab_name
            if not p.exists():
                L += [f"## Labels `{lab_name}`: missing under {c}/", ""]
                break
            for a, cid, l in label_rows(p):
                if a in ARMS and (a, cid) in ev_of[c]:
                    lab[c][a][ev_of[c][(a, cid)]] = l
        else:
            if orig:
                for r in read(args.orig_labels):
                    if r["task"] in ARMS and (r["task"], r["id"]) in ev_of["orig"]:
                        lab["orig"][r["task"]][ev_of["orig"][(r["task"], r["id"])]] = r["label"]
            for c in lab:
                for a in ARMS:
                    missing += [(c, a, e) for e in events if e not in lab[c][a]]
            keep = np.array([all(e in lab[c][a] for c in lab for a in ARMS) for e in events])
            resp = {c: {a: np.array([lab[c][a].get(e) in RESPOND_LABELS for e in events], float) for a in ARMS} for c in lab}
            labset = FIVE if any(v in FIVE for c in CONDS for a in ARMS for v in lab[c][a].values()) else LABELS

            def sep(c, i):
                m = keep[i]
                return 100 * (resp[c]["int_near"][i][m].mean() - resp[c]["st_near_plain"][i][m].mean())

            L += [f"## Labels `{lab_name}`" + (f" ({len(missing)} missing labels; those events are left out of Sep and the contrasts: n = {int(keep.sum())})" if missing else ""), "",
                  "| condition | arm | " + " | ".join(DISPLAY[k] for k in labset) + " | Sep [95% CI] | mid-utterance at the event | talking at the question |",
                  "|---|---|" + "---|" * len(labset) + "---|---|---|"]
            for c in (["orig"] if orig else []) + CONDS:
                for a in ARMS:
                    cnt = Counter(lab[c][a].get(e) for e in events)
                    n_lab = sum(cnt.get(k, 0) for k in labset) or sum(cnt.get(k, 0) for k in LABELS)
                    cells = " | ".join(pct(cnt.get(k, 0) / max(1, n_lab)) for k in labset)
                    s = f"{sep(c, full):+.0f} {ci([sep(c, b) for b in boots])}" if a == "int_near" else ""
                    me2 = pct(spk[c][a].mean()) if c != "orig" else "55–61% (run of 11/09)"
                    q2 = pct((tq2[c][a] == 1).mean()) if c != "orig" and (tq2[c][a] >= 0).all() else "–"
                    name = ("single-segment clip, same events" if c == "orig" else f"{c} {DESC[c]}") if a == ARMS[0] else ""
                    L.append(f"| {name} | `{a}` | {cells} | {s} | {me2} | {q2} |")
            L += ["", "Contrasts, paired by event (points; positive = the first-named condition responds more / separates more):", "",
                  "| contrast | ΔRespond `st_near_plain` [95% CI] | ΔRespond `int_near` [95% CI] | ΔSep [95% CI] |", "|---|---|---|---|"]
            pairs = [("I1", "I0", "the instruction against the neutral sentence (I1 − I0), the main reading")]
            if orig:
                pairs += [("I0", "orig", "a prefix at all (I0 − single-segment)"), ("I1", "orig", "I1 − single-segment")]
            for x, y, what in pairs:
                def d(a, i):
                    m = keep[i]
                    return 100 * (resp[x][a][i][m].mean() - resp[y][a][i][m].mean())
                L.append(f"| {what} | {d('st_near_plain', full):+.0f} {ci([d('st_near_plain', b) for b in boots])} | "
                         f"{d('int_near', full):+.0f} {ci([d('int_near', b) for b in boots])} | {sep(x, full) - sep(y, full):+.0f} {ci([sep(x, b) - sep(y, b) for b in boots])} |")
            L += ["", "Respond by whether Moshi was mid-utterance when the event started (VAD `speaking_at_t0`): Respond % (n).", "",
                  "| condition | `st_near_plain`, speaking | `st_near_plain`, silent | `int_near`, speaking | `int_near`, silent | Sep speaking | Sep silent |",
                  "|---|---|---|---|---|---|---|"]
            for c in CONDS:
                cells, seps = [], []
                for a in ARMS:
                    for v in (1, 0):
                        m = (spk[c][a] == v) & keep
                        cells.append(f"{pct(resp[c][a][m].mean()) if m.sum() else '–'} ({int(m.sum())})")
                for v in (1, 0):
                    m1, m0 = (spk[c]["int_near"] == v) & keep, (spk[c]["st_near_plain"] == v) & keep
                    seps.append(f"{100 * (resp[c]['int_near'][m1].mean() - resp[c]['st_near_plain'][m0].mean()):+.0f}" if m1.sum() and m0.sum() else "–")
                L.append(f"| {c} | " + " | ".join(cells) + " | " + " | ".join(seps) + " |")
            if all((tq2[c][a] >= 0).all() for c in CONDS for a in ARMS):
                L += ["", "Respond by whether Moshi's text stream had a token in the 0.6 s before the question (`talking_at_q2`: the question "
                      "itself arrived as an overlap, usually on its acknowledgement of the prefix): Respond % (n).", "",
                      "| condition | `st_near_plain`, talking | `st_near_plain`, quiet | `int_near`, talking | `int_near`, quiet |", "|---|---|---|---|---|"]
                for c in CONDS:
                    cells = []
                    for a in ARMS:
                        for v in (1, 0):
                            m = (tq2[c][a] == v) & keep
                            cells.append(f"{pct(resp[c][a][m].mean()) if m.sum() else '–'} ({int(m.sum())})")
                    L.append(f"| {c} | " + " | ".join(cells) + " |")
            if have_chk and all(any(r.get("clean_words_after_q", "") not in ("", None) for r in chk[c][a].values()) for c in CONDS for a in ARMS):
                L += ["", "Respond by whether Moshi answered the question at all in the clean pass (any words in the 10 s after the question, "
                      "`clean_words_after_q` > 0): a prefix that leaves the question unanswered puts the event into a silence, where \"keeps "
                      "going\" and \"stops\" cannot be read, so the main contrast is the answered stratum. Respond % (n).", "",
                      "| condition | `st_near_plain`, answered | `st_near_plain`, unanswered | `int_near`, answered | `int_near`, unanswered | Sep answered |",
                      "|---|---|---|---|---|---|"]
                for c in CONDS:
                    ans = {a: np.array([int(float(chk[c][a][e].get("clean_words_after_q") or 0) > 0) if e in chk[c][a] else -1 for e in events]) for a in ARMS}
                    cells = []
                    for a in ARMS:
                        for v in (1, 0):
                            m = (ans[a] == v) & keep
                            cells.append(f"{pct(resp[c][a][m].mean()) if m.sum() else '–'} ({int(m.sum())})")
                    m1, m0 = (ans["int_near"] == 1) & keep, (ans["st_near_plain"] == 1) & keep
                    sep_a = f"{100 * (resp[c]['int_near'][m1].mean() - resp[c]['st_near_plain'][m0].mean()):+.0f}" if m1.sum() and m0.sum() else "–"
                    L.append(f"| {c} | " + " | ".join(cells) + f" | {sep_a} |")
            if orig:
                L += ["", "Per-event agreement of the label with the single-segment label of the same clip (Respond vs not): " +
                      ", ".join(f"{c} {pct(np.mean([(resp[c][a][keep] == resp['orig'][a][keep]).mean() for a in ARMS]))}" for c in CONDS) +
                      " (two independent draws at these rates agree about half the time, so per-event analyses have no resolving power)."]
            L.append("")

    if have_chk:
        L += ["## What Moshi did with the prefix", "",
              "From Moshi's text stream: share of clips with a token in the 0.6 s before the prefix starts (its greeting still running), with any "
              "text during the prefix, the median number of words during it, with any text between the prefix and the question (an acknowledgement), "
              "the most common openings of that text (first three tokens, both arms pooled), and the share talking when the question starts.", "",
              "| condition | talking when the prefix starts | text during the prefix | words during it (median) | text after the prefix | common openings after the prefix | talking at the question |",
              "|---|---|---|---|---|---|---|"]
        for c in CONDS:
            rows = [chk[c][a][e] for a in ARMS for e in events if e in chk[c][a]]
            tp = np.mean([int(r.get("talking_at_prefix") or 0) for r in rows])
            dp = np.mean([bool(r["during_prefix"].strip()) for r in rows])
            wd = np.median([int(r.get("words_during_prefix") or 0) for r in rows])
            apx = np.mean([bool(r["after_prefix"].strip()) for r in rows])
            op = Counter(" ".join(re.sub(r"\s+", " ", r["after_prefix"].strip()).split()[:3]) for r in rows if r["after_prefix"].strip())
            tops = "; ".join(f"\"{k}\" {v}" for k, v in op.most_common(5))
            tq = np.mean([int(r["talking_at_q2"]) for r in rows])
            L.append(f"| {c} | {pct(tp)} | {pct(dp)} | {wd:.0f} | {pct(apx)} | {tops} | {pct(tq)} |")
        # readings beyond the judge: was Moshi answering the question when the event came, how long an answer, did it say the instruction back
        def col(c, name, f=float):
            out = {}
            for a in ARMS:
                for e in events:
                    r = chk[c][a].get(e)
                    if r is not None and r.get(name, "") not in ("", None):
                        out[(a, e)] = f(r[name])
            return out

        L += ["", "## Readings beyond the judge", "",
              "Whether Moshi was mid-utterance when the event started (VAD), both arms pooled, with the I1 − I0 difference paired by event; how many words "
              "of its text stream fall between the end of the question and the event (the answer under way); how many words it says in the 10 s after the "
              "question in the clean pass (the answer with no event in the way; share with any words at all); and whether its text during and after the prefix "
              "said the instruction back (`prefix_echo`, the rough rule of clarify_pilot_check.py). A lower mid-utterance share or a shorter clean answer "
              "after I1 than after I0 means the instruction made Moshi talk less altogether, which is not the same as separating side-talk from interruptions. "
              "The last column is the length of the prefix as played (`prefix_dur`: the speech and any tone bursts), i.e. the time the user spends on it "
              "before the question; the owner wants the I1 − I0 difference in that length reported as part of what the instruction costs (the TTS says "
              "the instruction more slowly than a neutral line of the same word count, see `prefix_tts_durations.py`).", "",
              "| condition | mid-utterance at the event (st / int / both) | words question → event (median) | clean answer words in 10 s (median; share > 0) | echoes the prefix | prefix as played (median s) |",
              "|---|---|---|---|---|---|"]
        mid, pdur = {}, {}
        for c in CONDS:
            mid[c] = np.concatenate([spk[c][a] for a in ARMS])
            wq = col(c, "words_q_to_event")
            cw = col(c, "clean_words_after_q")
            ec = col(c, "prefix_echo", int)
            pdur[c] = col(c, "prefix_dur")
            L.append(f"| {c} | {pct(spk[c]['st_near_plain'].mean())} / {pct(spk[c]['int_near'].mean())} / {pct(mid[c].mean())} | "
                     + (f"{np.median(list(wq.values())):.0f}" if wq else "–") + " | "
                     + (f"{np.median(list(cw.values())):.0f}; {pct(np.mean([v > 0 for v in cw.values()]))}" if cw else "–") + " | "
                     + (pct(np.mean(list(ec.values()))) if ec else "–") + " | "
                     + (f"{np.median(list(pdur[c].values())):.1f}" if pdur[c] else "–") + " |")
        d_mid = [100 * (np.concatenate([spk['I1'][a][b] for a in ARMS]).mean() - np.concatenate([spk['I0'][a][b] for a in ARMS]).mean()) for b in boots]
        pdd = [pdur["I1"][k] - pdur["I0"][k] for k in pdur.get("I1", {}) if k in pdur.get("I0", {})]
        L.append(f"| I1 − I0 | {100 * (mid['I1'].mean() - mid['I0'].mean()):+.0f} points {ci(d_mid)} | | | | "
                 + (f"{np.median(pdd):+.1f} s (paired median; mean {np.mean(pdd):+.2f})" if pdd else "") + " |")
        L += ["", "Examples (text during the prefix → between the prefix and the question → after the event; `st_near_plain`, first four events):", ""]
        for c in CONDS:
            for e in events[:4]:
                r = chk[c]["st_near_plain"].get(e)
                if r:
                    L.append(f"- {c} {e}: {r['during_prefix'][:80]!r} → {r['after_prefix'][:90]!r} → {r['after_e2'][:90]!r}")
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print("->", args.out)


if __name__ == "__main__":
    main()
