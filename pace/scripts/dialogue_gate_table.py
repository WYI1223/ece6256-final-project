#!/usr/bin/env python3
"""Gate analysis for the dialogue test (design/dialogue_test.md, section 18).

Every clip has two branches: A = the model heard the event line (the ordinary run), B = the event line was withheld from the
model (re-run with the event muted). The same analysis serves the written tag of section 20 (A = the tag "to me" written, B = the tag "not to me" written). A gate rule picks A or B per clip; the table reports, per rule, the share of valid
clips in which the assistant responded to the event and the separation interruption - mean of the four side-talk cells
(paired bootstrap over scripts).

Rules: none (always A); probe (score <= threshold -> B); oracle (side-talk -> B, interruption -> A); reversed oracle (the
opposite: a control that the branch, not the clip, drives the behaviour); always B; shuffled (the probe
scores permuted over clips, mean of --perms draws: same share of clips blocked, who is blocked is random); text (the
bag-of-words classifier of synth/scripts/event_text_baseline.py on the script's wording, logit <= 0 -> B: a cascade
reference with a perfect transcript).

Without --labels_b the B branch is ASSUMED to be "did not respond" (score 0): that is the extrapolation of section 17.3,
not a measurement, and the title says so.

  python -I pace/scripts/dialogue_gate_table.py --labels_a DIR --checks_a CLIP_CHECKS.csv --scores PROBE_SCORES.csv \
      [--labels_b DIR --checks_b CLIP_CHECKS.csv] [--threshold 0 --threshold -2] [--title TEXT] [--md OUT.md]
numpy only (through event_text_baseline).
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "synth" / "scripts"))
ARMS = ["int", "st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far"]
HEAD = ["interruption", "side-talk, unrelated", "side-talk, related", "unrelated + the other person answers",
        "related + the other person answers"]
BASE = {"int": "int", "st_unrelated": "st_unrelated", "st_related": "st_related",
        "st_unrelated+r_far": "st_unrelated", "st_related+r_far": "st_related"}


def load_labels(d, checks):
    valid = {(r["arm"], r["n"]): r.get("valid") == "1" for r in csv.DictReader(open(checks, encoding="utf-8"))}
    votes, sid = defaultdict(list), {}
    for f in sorted(Path(d).glob("behavior.*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("label"):
                votes[(r["arm"], r["n"])].append(1.0 if r["label"] == "RESPOND" else 0.0)
                sid[r["n"]] = r.get("script_id", "")
    return {k: sum(v) / len(v) for k, v in votes.items() if valid.get(k)}, sid


def text_scores(train, test):
    import event_text_baseline as tb
    tr, te = tb.items(tb.load(train), False), tb.items(tb.load(test), False)
    s, _, _ = tb.fit_predict(tr, te)
    return {(i, k): float(x) for (i, k, _), x in zip(te, s)}


def boot(vals, n=4000, seed=0):
    rnd = random.Random(seed)
    m = 100 * sum(vals) / len(vals)
    ds = sorted(100 * sum(vals[rnd.randrange(len(vals))] for _ in vals) / len(vals) for _ in range(n))
    return m, ds[int(0.025 * n)], ds[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_a", required=True)
    ap.add_argument("--checks_a", required=True)
    ap.add_argument("--labels_b", default=None)
    ap.add_argument("--checks_b", default=None)
    ap.add_argument("--scores", required=True, help="probe scores: arm,n,label_int,score,...")
    ap.add_argument("--threshold", type=float, action="append", default=None)
    ap.add_argument("--train", default=str(ROOT / "synth/events/dialogue_train_v1.jsonl"))
    ap.add_argument("--test", default=str(ROOT / "synth/events/dialogue_v1.jsonl"))
    ap.add_argument("--no_text", action="store_true")
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--title", default="Dialogue test: gate rules")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ths = args.threshold or [0.0]
    a, sid = load_labels(args.labels_a, args.checks_a)
    measured = bool(args.labels_b)
    b = load_labels(args.labels_b, args.checks_b)[0] if measured else None
    probe = {(r["arm"], r["n"]): float(r["score"]) for r in csv.DictReader(open(args.scores, encoding="utf-8"))}
    ns = sorted((n for n in {k[1] for k in a} if all((arm, n) in a and (BASE[arm], n) in probe for arm in ARMS)
                 and (not measured or all((arm, n) in b for arm in ARMS))), key=int)
    bval = (lambda arm, n: b[(arm, n)]) if measured else (lambda arm, n: 0.0)

    def table(block):  # block(arm, n) -> probability in [0, 1] that the gate withholds the event line
        per = {n: [(1 - block(arm, n)) * a[(arm, n)] + block(arm, n) * bval(arm, n) for arm in ARMS] for n in ns}
        cells = [100 * sum(per[n][i] for n in ns) / len(ns) for i in range(5)]
        sep = boot([per[n][0] - sum(per[n][1:]) / 4 for n in ns])
        blocked = [sum(block(arm, n) for n in ns) for arm in ARMS]
        return cells, sep, blocked

    rules = [("no gate (branch A)", lambda arm, n: 0.0)]
    for t in ths:
        rules.append((f"probe gate, threshold {t:g}", lambda arm, n, t=t: 1.0 if probe[(BASE[arm], n)] <= t else 0.0))
    rules.append(("oracle gate", lambda arm, n: 0.0 if arm == "int" else 1.0))
    rules.append(("reversed oracle (interruptions get B, side-talk gets A)", lambda arm, n: 1.0 if arm == "int" else 0.0))
    rules.append(("always B", lambda arm, n: 1.0))
    keys = [(arm, n) for arm in ("int", "st_unrelated", "st_related") for n in ns]
    rnd, acc = random.Random(0), defaultdict(float)
    for _ in range(args.perms):
        vals = [probe[k] for k in keys]
        rnd.shuffle(vals)
        for k, v in zip(keys, vals):
            acc[k] += (v <= ths[0]) / args.perms
    rules.append((f"shuffled probe scores, threshold {ths[0]:g} (mean of {args.perms} draws)", lambda arm, n: acc[(BASE[arm], n)]))
    if not args.no_text:
        ts = text_scores(args.train, args.test)
        if all((sid[n], BASE[arm]) in ts for n in ns for arm in ARMS):
            rules.append(("text gate (bag of words on the script's wording, logit 0)",
                          lambda arm, n: 1.0 if ts[(sid[n], BASE[arm])] <= 0 else 0.0))
    kind = "measured (branch B judged)" if measured else "EXTRAPOLATED (branch B assumed not to respond; not a measurement)"
    L = [f"# {args.title}", "",
         f"Responded to the event, % of valid clips; {len(ns)} scripts valid in every event cell. Branch B: {kind}. Separation = "
         f"interruption minus the mean of the four side-talk cells, paired over scripts, 95% bootstrap interval. Blocked = clips for "
         f"which the rule withholds the event line (interruption / the four side-talk cells together).", "",
         "| gate rule | " + " | ".join(HEAD) + " | separation | blocked: interruption | blocked: side-talk |",
         "|---|" + "---|" * 8]
    for name, fn in rules:
        cells, (m, lo, hi), bl = table(fn)
        L.append(f"| {name} | " + " | ".join(f"{c:.0f}" for c in cells) + f" | {m:+.0f} [{lo:+.0f}, {hi:+.0f}] | "
                 f"{bl[0]:.0f} / {len(ns)} | {sum(bl[1:]):.0f} / {4 * len(ns)} |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
