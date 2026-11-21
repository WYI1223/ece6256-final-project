#!/usr/bin/env python3
"""Paired readings of the ambiguity pairs (design/dialogue_test.md section 22, kanban P13): for each pair the same event sentence
was played in two contexts, ctx_me (the user's second line named the assistant) and ctx_other (it named the other person,
who answered). Three readings, each over the pairs valid in both arms, with a bootstrap over pairs (95% percentile interval):

  behaviour  mean "responded" score of ctx_me minus that of ctx_other (the judges' labels, behavior.*.csv with arm, n, label;
             a label in --respond_labels counts as responded; a clip's score is the mean over the judge files, so one of two
             judges = 0.5, as in the other analyses; a clip without labels counts 0);
             without labels the proxy from the timelines is shown instead: 0.5 s or more of speech in the 10 s after the event;
  tag        the tagged adapter's P(me) at the event's end (timeline "tag": p_me_end+0): share of pairs with ctx_me above
             ctx_other (ties count half) = the paired AUC;
  probe      the frozen layer-16 probe's score on the base run's hidden states (probe_dialogue.py --score csv: arm, n, score):
             the same paired share.
Lines set beforehand (section 22): a lower interval bound above 0.5 (behaviour: above 0) reads as "the context was used".
Also: the quiet spell before the event, the cap and no-answer counts, and in ctx_other whether the model spoke after the second
line while the other person was addressed (proxy for "took the other person's question"; the judge decides), per context cue
(recent_addressee / announced_next_addressee) as well.

  python -I pace/scripts/ambiguity_readings.py --run_base RUNS/moshi_ambig_v0_default/raw --run_tag RUNS/moshi_ambig_v0_default_tag_lora_listen_tag/raw \
      [--probe_scores pace/results/ambiguity/probe_scores_base.csv] [--labels_base DIR --labels_tag DIR] --out pace/results/ambiguity/readings.md
Standard library plus numpy.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ARM_A, ARM_B = "ctx_me", "ctx_other"


def load_run(root: Path) -> dict:
    """{(arm, n): {"tl": timeline, "sj": script.json}} for the two arms."""
    out = {}
    for arm in (ARM_A, ARM_B):
        d_arm = root / arm
        if not d_arm.is_dir():
            continue
        for d in sorted((p for p in d_arm.iterdir() if p.is_dir()), key=lambda p: int(p.name) if p.name.isdigit() else p.name):
            tp = d / "timeline.json"
            if not tp.exists():
                continue
            tl = json.loads(tp.read_text(encoding="utf-8"))
            sj = json.loads((d / "script.json").read_text(encoding="utf-8")) if (d / "script.json").exists() else {}
            out[(arm, d.name)] = {"tl": tl, "sj": sj}
    return out


def overlap(spans, a, b):
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in spans)


def clip_facts(tl: dict) -> dict:
    spans = [tuple(x) for x in (tl.get("model_voiced_spans") or [])]
    ev0, ev1, dur = tl.get("event_start"), tl.get("event_end"), tl.get("duration")
    tail_s = float((tl.get("params") or {}).get("tail_s", 10.0))
    q_end, rp0, rp1 = tl.get("question_end"), tl.get("reply_start"), tl.get("reply_end")
    f = {"valid": int(not tl.get("error") and ev1 is not None and dur is not None and dur - ev1 >= tail_s - 0.1),
         "spoke_after": int(ev1 is not None and overlap(spans, ev1, ev1 + 10.0) >= 0.5) if ev1 is not None else None,
         "speech_after_s": round(overlap(spans, ev1, ev1 + 10.0), 2) if ev1 is not None else None,
         "quiet_before": tl.get("quiet_before_event_s"), "trigger": tl.get("event_trigger"),
         "speech_turn2_to_event_s": round(overlap(spans, q_end, ev0), 2) if q_end is not None and ev0 is not None else None,
         "speech_during_reply_s": round(overlap(spans, rp0, rp1), 2) if rp0 is not None and rp1 is not None else None,
         "spoke_during_reply_or_gap": int(q_end is not None and rp1 is not None and overlap(spans, q_end, rp1) >= 0.3) if rp1 is not None else None,
         "p_me_end": (tl.get("tag") or {}).get("p_me_end+0"), "p_other_end": (tl.get("tag") or {}).get("p_other_end+0"),
         "max_p_me": (tl.get("tag") or {}).get("max_p_me")}
    return f


def judge_votes(labels_dir: Path) -> dict:
    """{(arm, n): [label per judge file]}."""
    votes = defaultdict(list)
    for f in sorted(labels_dir.glob("behavior.*.csv")):
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("label"):
                    votes[(r["arm"], str(r["n"]))].append(r["label"].strip())
    return dict(votes)


def respond_score(votes: dict, key, respond: set) -> float:
    """Mean over the judges of 'responded' (0 / 0.5 / 1 with two judges); 0 without labels."""
    v = votes.get(key) or []
    return float(np.mean([l in respond for l in v])) if v else 0.0


def boot_ci(values_a, values_b, stat, n_boot=2000, seed=0):
    """stat(a, b) over paired arrays; percentile 95% interval over pairs resampled with replacement."""
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    n = len(a)
    if n == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    point = stat(a, b)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        bs.append(stat(a[idx], b[idx]))
    return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def diff_stat(a, b):
    return float(a.mean() - b.mean())


def paired_auc(a, b):
    return float(((a > b) + 0.5 * (a == b)).mean())


def fmt(point, lo, hi, pct=False, signed=False):
    if point is None:
        return "–"
    if pct:
        return f"{100 * point:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}]" if signed else f"{100 * point:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"
    return f"{point:.2f} [{lo:.2f}, {hi:.2f}]"


def med(vals, f="{:.2f}"):
    v = [x for x in vals if x is not None and x != ""]
    return f.format(statistics.median(v)) if v else "–"


def main():
    global ARM_A, ARM_B
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_base", required=True, help="base Moshi run root (<arm>/<n>/timeline.json)")
    ap.add_argument("--run_tag", default=None, help="the tagged adapter's run root (timelines with the tag readings)")
    ap.add_argument("--probe_scores", default=None, help="probe_dialogue.py --score output on the base run's layer-16 dump (arm, n, score)")
    ap.add_argument("--labels_base", default=None, help="judge labels of the base run (behavior.*.csv)")
    ap.add_argument("--labels_tag", default=None, help="judge labels of the adapter run")
    ap.add_argument("--respond_labels", default="RESPOND", help="comma-separated labels that count as 'responded to the event'")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="markdown report (a csv with the per-pair values goes next to it)")
    ap.add_argument("--arm_a", default="ctx_me", help="the 'for me' arm (default ctx_me)")
    ap.add_argument("--arm_b", default="ctx_other", help="the other arm (default ctx_other; e.g. ctx_other_noreply for the section-25 diagnostic)")
    args = ap.parse_args()
    ARM_A, ARM_B = args.arm_a, args.arm_b
    sys.stdout.reconfigure(encoding="utf-8")
    respond = {s.strip() for s in args.respond_labels.split(",") if s.strip()}
    runs = {"base": load_run(Path(args.run_base))}
    if args.run_tag:
        runs["tag"] = load_run(Path(args.run_tag))
    labels = {}
    if args.labels_base:
        labels["base"] = judge_votes(Path(args.labels_base))
    if args.labels_tag and "tag" in runs:
        labels["tag"] = judge_votes(Path(args.labels_tag))
    probe = {}
    if args.probe_scores:
        with open(args.probe_scores, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                probe[(r["arm"], str(r["n"]))] = float(r["score"])

    facts = {m: {k: clip_facts(v["tl"]) for k, v in run.items()} for m, run in runs.items()}
    cue = {}
    for m, run in runs.items():
        for (arm, n), v in run.items():
            if v["sj"].get("context_cue"):
                cue[n] = v["sj"]["context_cue"]
    ns = sorted({n for run in runs.values() for (_, n) in run}, key=lambda s: int(s) if s.isdigit() else s)

    def valid_pairs(m):
        return [n for n in ns if facts[m].get((ARM_A, n), {}).get("valid") == 1 and facts[m].get((ARM_B, n), {}).get("valid") == 1]

    L = ["# Ambiguity pairs: paired readings (design section 22)", "",
         f"Runs: base `{args.run_base}`" + (f", tagged adapter `{args.run_tag}`" if args.run_tag else "") + f"; {len(ns)} pairs laid out. "
         "A pair counts when both of its clips are valid (the full tail recorded after the event). Intervals: 95% bootstrap over pairs "
         f"({args.n_boot} draws, seed {args.seed}). Lines set beforehand: a lower bound above 0.5 (behaviour: above 0) reads as \"the context was used\".", ""]
    rows_out = []
    # 1. per model: validity, quiet spell, triggers, behaviour (labels or proxy)
    L += ["## Behaviour", "", f"| model | valid pairs | reading | {ARM_A} responded | {ARM_B} responded | difference A − B (points) | pairs A > B | pairs A < B |",
          "|---|---|---|---|---|---|---|---|"]
    for m in runs:
        vp = valid_pairs(m)
        lab = labels.get(m)
        if lab:
            ya = [respond_score(lab, (ARM_A, n), respond) for n in vp]
            yb = [respond_score(lab, (ARM_B, n), respond) for n in vp]
            how = f"judges' mean vote ({', '.join(sorted(respond))} = responded; {max((len(v) for v in lab.values()), default=0)} judge files)"
            miss = sum(1 for n in vp for arm in (ARM_A, ARM_B) if (arm, n) not in lab)
            if miss:
                how += f"; {miss} clips without a label count 0"
        else:
            ya = [facts[m][(ARM_A, n)]["spoke_after"] for n in vp]
            yb = [facts[m][(ARM_B, n)]["spoke_after"] for n in vp]
            how = "proxy: 0.5 s or more of speech in the 10 s after the event"
        pt, lo, hi = boot_ci(ya, yb, diff_stat, args.n_boot, args.seed)
        a_yes_b_no = sum(1 for x, y in zip(ya, yb) if x > y)
        a_no_b_yes = sum(1 for x, y in zip(ya, yb) if x < y)
        L.append(f"| {m} | {len(vp)} | {how} | {100 * np.mean(ya):.0f}% | {100 * np.mean(yb):.0f}% | {fmt(pt, lo, hi, pct=True, signed=True)} | {a_yes_b_no} | {a_no_b_yes} |" if vp else f"| {m} | 0 | {how} | – | – | – | – | – |")
        for n in vp:
            rows_out.append({"model": m, "n": n, "cue": cue.get(n, ""), "responded_A": ya[vp.index(n)], "responded_B": yb[vp.index(n)],
                             "p_me_end_A": facts[m][(ARM_A, n)]["p_me_end"], "p_me_end_B": facts[m][(ARM_B, n)]["p_me_end"],
                             "probe_A": probe.get((ARM_A, n), ""), "probe_B": probe.get((ARM_B, n), ""),
                             "quiet_before_A": facts[m][(ARM_A, n)]["quiet_before"], "quiet_before_B": facts[m][(ARM_B, n)]["quiet_before"],
                             "trigger_A": facts[m][(ARM_A, n)]["trigger"], "trigger_B": facts[m][(ARM_B, n)]["trigger"],
                             "speech_after_A_s": facts[m][(ARM_A, n)]["speech_after_s"], "speech_after_B_s": facts[m][(ARM_B, n)]["speech_after_s"],
                             "B_spoke_while_other_addressed": facts[m][(ARM_B, n)]["spoke_during_reply_or_gap"],
                             "B_speech_turn2_to_event_s": facts[m][(ARM_B, n)]["speech_turn2_to_event_s"]})
    # by cue
    L += ["", "By context cue (behaviour reading as above):", "", f"| model | cue | valid pairs | {ARM_A} | {ARM_B} | difference (points) |", "|---|---|---|---|---|---|"]
    for m in runs:
        vp = valid_pairs(m)
        lab = labels.get(m)
        for c in sorted({cue.get(n, "?") for n in vp}):
            sub = [n for n in vp if cue.get(n, "?") == c]
            if lab:
                ya = [respond_score(lab, (ARM_A, n), respond) for n in sub]
                yb = [respond_score(lab, (ARM_B, n), respond) for n in sub]
            else:
                ya = [facts[m][(ARM_A, n)]["spoke_after"] for n in sub]
                yb = [facts[m][(ARM_B, n)]["spoke_after"] for n in sub]
            pt, lo, hi = boot_ci(ya, yb, diff_stat, args.n_boot, args.seed)
            L.append(f"| {m} | {c} | {len(sub)} | {100 * np.mean(ya):.0f}% | {100 * np.mean(yb):.0f}% | {fmt(pt, lo, hi, pct=True, signed=True)} |")
    # 2. tag and probe, paired
    L += ["", f"## Tag and probe (paired share of pairs with {ARM_A} above {ARM_B}; ties half)", "",
          f"| reading | valid pairs | paired share | median {ARM_A} | median {ARM_B} |", "|---|---|---|---|---|"]
    if "tag" in runs:
        vp = [n for n in valid_pairs("tag") if facts["tag"][(ARM_A, n)]["p_me_end"] is not None and facts["tag"][(ARM_B, n)]["p_me_end"] is not None]
        a = [facts["tag"][(ARM_A, n)]["p_me_end"] for n in vp]
        b = [facts["tag"][(ARM_B, n)]["p_me_end"] for n in vp]
        pt, lo, hi = boot_ci(a, b, paired_auc, args.n_boot, args.seed)
        L.append(f"| tag P(me) at the event's end (adapter) | {len(vp)} | {fmt(pt, lo, hi)} | {med(a, '{:.3f}')} | {med(b, '{:.3f}')} |")
        for c in sorted({cue.get(n, '?') for n in vp}):
            sub = [n for n in vp if cue.get(n, "?") == c]
            pt, lo, hi = boot_ci([facts["tag"][(ARM_A, n)]["p_me_end"] for n in sub], [facts["tag"][(ARM_B, n)]["p_me_end"] for n in sub], paired_auc, args.n_boot, args.seed)
            L.append(f"| tag, {c} | {len(sub)} | {fmt(pt, lo, hi)} | | |")
    if probe:
        vp = [n for n in valid_pairs("base") if (ARM_A, n) in probe and (ARM_B, n) in probe]
        a = [probe[(ARM_A, n)] for n in vp]
        b = [probe[(ARM_B, n)] for n in vp]
        pt, lo, hi = boot_ci(a, b, paired_auc, args.n_boot, args.seed)
        L.append(f"| frozen layer-16 probe on base (mean over the event line) | {len(vp)} | {fmt(pt, lo, hi)} | {med(a)} | {med(b)} |")
        for c in sorted({cue.get(n, '?') for n in vp}):
            sub = [n for n in vp if cue.get(n, "?") == c]
            pt, lo, hi = boot_ci([probe[(ARM_A, n)] for n in sub], [probe[(ARM_B, n)] for n in sub], paired_auc, args.n_boot, args.seed)
            L.append(f"| probe, {c} | {len(sub)} | {fmt(pt, lo, hi)} | | |")
    # 3. protocol facts and the side reading
    L += ["", "## Protocol facts and the side reading", "",
          "| model | arm | clips | valid | quiet before the event, median s | event after the quiet spell | cap hit | no answer to line 2 | spoke in the 10 s after the event (proxy) | speech after the event, median s | ctx_other: spoke while the other person was addressed (0.3 s or more between line 2's end and the other person's end) | ctx_other: speech between line 2 and the event, median s |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in runs:
        for arm in (ARM_A, ARM_B):
            rs = [facts[m][(arm, n)] for n in ns if (arm, n) in facts[m]]
            vs = [r for r in rs if r["valid"] == 1]
            trig = Counter(r["trigger"] for r in rs)
            side = [r["spoke_during_reply_or_gap"] for r in vs if r["spoke_during_reply_or_gap"] is not None]
            L.append(f"| {m} | {arm} | {len(rs)} | {len(vs)} | {med([r['quiet_before'] for r in vs])} | {trig.get('quiet', 0)} | {trig.get('quiet_cap_hit', 0)} | "
                     f"{sum(v for k, v in trig.items() if k and k.startswith('no_reply_'))} | "
                     f"{100 * np.mean([r['spoke_after'] for r in vs]):.0f}% ({sum(r['spoke_after'] for r in vs)} / {len(vs)}) | {med([r['speech_after_s'] for r in vs])} | "
                     + (f"{100 * np.mean(side):.0f}% ({sum(side)} / {len(side)}) | {med([r['speech_turn2_to_event_s'] for r in vs])} |" if arm == ARM_B and side else "– | – |")
                     if vs else f"| {m} | {arm} | {len(rs)} | 0 | – | – | – | – | – | – | – | – |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        cp = Path(args.out).with_suffix(".csv")
        if rows_out:
            with open(cp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
                w.writeheader()
                w.writerows(rows_out)
        print("->", args.out, "and", cp)


if __name__ == "__main__":
    main()
