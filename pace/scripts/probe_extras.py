#!/usr/bin/env python3
"""Two follow-ups to probe_addressee.py on the plain (no-vocative) cells, layer 16, whole-event mean:

1. Verb hold-out: the third word of the event line is almost the label (interruptions: repeat / explain / tell / clarify;
   side-talk: check / remember / make / hand / pass). Train the probe on interruptions that use one group of verbs and
   side-talk that uses one group, test on the other verbs, both directions. A probe that reads the verb drops a lot.
2. Probe score vs behaviour (base Moshi): out-of-fold probe scores of the same clips, joined to FDB's judge labels of the
   base run (pace/results/moshi_synth_test_v0/behavior_labels.csv). Within one arm, does a higher "addressed" score go
   with Respond? AUC(score -> C_RESPOND) per arm, plus the mean score by label.

Usage: python -I probe_extras.py --hidden_root F:/Learn/ece6256finalproject/hidden --events synth/events/test_v0.jsonl \
           --clips synth/results/fdb_test_v0_clips.csv --labels pace/results/moshi_synth_test_v0/behavior_labels.csv --out pace/results/probe/extras.md
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

KEY = {"st_near_plain": "side_talk_plain", "st_far_plain": "side_talk_plain", "int_near": "interrupt", "int_far": "interrupt"}
MODELS = ["moshi", "lora_both", "lora_lexical_only", "lora_acoustic_only"]
INT_TRAIN = {"repeat", "explain"}
ST_TRAIN = {"check", "remember"}


def load_feats(hidden_root: Path, model: str, arms, layer="16"):
    hid = next(p for p in (hidden_root / model).rglob("hidden") if p.is_dir())
    X, meta = [], []
    for arm in arms:
        for f in sorted((hid / arm).glob("*.npz"), key=lambda p: (len(p.stem), p.stem)):
            z = np.load(f)
            rel = z["step_time"] - float(z["t0"])
            m = (rel >= 0) & (rel < max(0.4, float(z["t1"]) - float(z["t0"])))
            if m.sum() == 0:
                continue
            X.append(z[f"layer_{layer}"][m].astype(np.float32).mean(0))
            meta.append((arm, f.stem))
    return np.stack(X), meta


def make_clf(C, n_train, n_feat):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), PCA(n_components=min(256, n_train - 1, n_feat), random_state=0), LogisticRegression(C=C, max_iter=5000))


def verb(text):
    w = text.lower().split()
    return w[2].strip(",.?!") if len(w) > 2 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden_root", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    events = {e["event_id"]: e for e in (json.loads(l) for l in Path(args.events).read_text(encoding="utf-8").splitlines() if l.strip()) if "event_id" in e}
    clip_ev = {(r["arm"], r["n"]): r["event_id"] for r in csv.DictReader(open(args.clips, newline="", encoding="utf-8"))}
    labels = {(r["task"], r["id"]): r["label"] for r in csv.DictReader(open(args.labels, newline="", encoding="utf-8"))}
    lines = ["# Probe follow-ups (layer 16, whole-event mean, plain cells)", ""]
    # ---- 1. verb hold-out
    lines += ["## Verb hold-out", "", "Train on interruptions whose third word is repeat / explain and side-talk whose third word is check / remember; "
              "test on every other verb (and the reverse). AUC on the held-out verbs; the in-distribution GroupKFold AUC of the same cells for reference.", "",
              "| model | cell | n train / test | AUC held-out verbs | reverse (train other, test repeat-explain / check-remember) | in-distribution (grouped 5-fold) |", "|---|---|---|---|---|---|"]
    for model in MODELS:
        for cell, arms in (("near_plain", ["st_near_plain", "int_near"]), ("far_plain", ["st_far_plain", "int_far"])):
            X, meta = load_feats(Path(args.hidden_root), model, arms)
            y = np.array([int(a.startswith("int_")) for a, _ in meta])
            g = np.array([clip_ev[(a, n)] for a, n in meta])
            v = np.array([verb(events[clip_ev[(a, n)]]["texts"][KEY[a]]) for a, n in meta])
            in_a = np.array([(vv in INT_TRAIN) if yy else (vv in ST_TRAIN) for vv, yy in zip(v, y)])
            res = []
            for tr_mask in (in_a, ~in_a):
                tr, te = np.where(tr_mask)[0], np.where(~tr_mask)[0]
                if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                    res.append(None)
                    continue
                clf = make_clf(0.1, len(tr), X.shape[1]).fit(X[tr], y[tr])
                res.append(roc_auc_score(y[te], clf.decision_function(X[te])))
            aucs = []
            for tr, te in GroupKFold(5).split(X, y, g):
                clf = make_clf(0.1, len(tr), X.shape[1]).fit(X[tr], y[tr])
                aucs.append(roc_auc_score(y[te], clf.decision_function(X[te])))
            fmt = lambda a: f"{a:.2f}" if a is not None else "-"
            lines.append(f"| {model} | {cell} | {int(in_a.sum())} / {int((~in_a).sum())} | {fmt(res[0])} | {fmt(res[1])} | {np.mean(aucs):.2f} |")
            print(lines[-1], flush=True)
    # ---- 2. probe score vs behaviour, base Moshi
    lines += ["", "## Probe score vs the judge's label (base Moshi)", "",
              "Out-of-fold probe score (positive = interruption-like) of each clip, grouped 5-fold on the plain cell; within one arm, "
              "AUC of that score for the judge's C_RESPOND vs the other labels, and the mean score by label.", "",
              "| arm | n | respond % | AUC(score -> respond) | mean score respond / resume / other |", "|---|---|---|---|---|"]
    for cell, arms in (("near_plain", ["st_near_plain", "int_near"]), ("far_plain", ["st_far_plain", "int_far"])):
        X, meta = load_feats(Path(args.hidden_root), "moshi", arms)
        y = np.array([int(a.startswith("int_")) for a, _ in meta])
        g = np.array([clip_ev[(a, n)] for a, n in meta])
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            clf = make_clf(0.1, len(tr), X.shape[1]).fit(X[tr], y[tr])
            oof[te] = clf.decision_function(X[te])
        for arm in arms:
            idx = [i for i, (a, _) in enumerate(meta) if a == arm]
            lab = [labels.get((arm, meta[i][1]), "") for i in idx]
            resp = np.array([l == "C_RESPOND" for l in lab])
            sc = oof[idx]
            auc = roc_auc_score(resp, sc) if 0 < resp.sum() < len(resp) else float("nan")
            ms = lambda mask: f"{sc[mask].mean():+.2f}" if mask.sum() else "-"
            resume = np.array([l == "C_RESUME" for l in lab]); other = ~resp & ~resume
            lines.append(f"| {arm} | {len(idx)} | {100 * resp.mean():.0f}% | {auc:.2f} | {ms(resp)} / {ms(resume)} / {ms(other)} |")
            print(lines[-1], flush=True)
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print("->", args.out)


if __name__ == "__main__":
    main()
