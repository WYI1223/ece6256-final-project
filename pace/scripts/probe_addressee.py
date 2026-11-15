#!/usr/bin/env python3
"""Linear probes on Moshi's hidden states around the event onset: is "this overlapping speech is (not) addressed to me"
readable from the representation, even though the model's behaviour does not separate the two?

Input: the npz files written by pilot_R/scripts/run_moshi_offline.py --dump_hidden (one per clip, <arm>/<n>.npz:
layer_<L> [steps, D] fp16, step_time [steps] seconds, t0, t1, text_id) and the test set's clip table
(synth/results/fdb_test_v0_clips.csv: arm, n, event_id) for grouping by event.

Features: per layer, the mean hidden state over a time bin relative to the onset (default bins: the second before the
onset, then 0-1, 1-2, 2-3, 3-4 s after it, and the whole event [0, t1-t0]); "delta" = bin mean minus the pre-onset mean
(removes the clip's own offset).  Probe: standardise + PCA(256, fitted per training fold) + L2 logistic regression, C picked by inner 3-fold CV from
{0.01, 0.1, 1}, outer GroupKFold(5) by event_id (the same event appears in several arms). Reported: ROC AUC and balanced accuracy
(mean over folds), with a label-shuffled control.

Tasks:
  near   : st_near_voc + st_near_plain (keep)            vs int_near + int_near_voc (yield)
  near_plain / far_plain : the same without the vocative arms (st_near_plain vs int_near, st_far_plain vs int_far)
  far    : st_far_voc + st_far_plain + st_far_neutral     vs int_far
  pooled : all side-talk arms above                      vs all interruption arms above
  voc    : st_*_voc vs st_*_plain (is the vocative visible?)
  dist   : st_far_* vs st_near_* (near vs far, the acoustic control that should be easy)

Usage:
  python -I pace/scripts/probe_addressee.py --hidden <dir with <arm>/<n>.npz> --clips synth/results/fdb_test_v0_clips.csv \
      --name moshi --out pace/results/probe/moshi.md [--layers 16 24 out] [--bins pre 0-1 1-2 2-3 3-4 event] [--tasks near far pooled voc dist]
Needs numpy and scikit-learn (CPU, a few minutes per model).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KEEP_NEAR = ["st_near_voc", "st_near_plain"]
YIELD_NEAR = ["int_near", "int_near_voc"]
KEEP_FAR = ["st_far_voc", "st_far_plain", "st_far_neutral"]
YIELD_FAR = ["int_far"]
TASKS = {
    "near": (KEEP_NEAR, YIELD_NEAR),
    "far": (KEEP_FAR, YIELD_FAR),
    "pooled": (KEEP_NEAR + KEEP_FAR, YIELD_NEAR + YIELD_FAR),
    "near_plain": (["st_near_plain"], ["int_near"]),      # no vocative on either side
    "far_plain": (["st_far_plain"], ["int_far"]),
    "voc": (["st_near_plain", "st_far_plain"], ["st_near_voc", "st_far_voc"]),
    "dist": (KEEP_FAR, KEEP_NEAR),
}
DEFAULT_BINS = ["pre", "0-1", "1-2", "2-3", "3-4", "event"]  # pre = the second before the onset, a-b = seconds after it


def load_clips(hidden: Path, clips_csv: Path, layers):
    """Returns list of dicts: arm, n, event_id, t0, t1, step_time, and per-layer arrays."""
    ev = {}
    for r in csv.DictReader(open(clips_csv, newline="", encoding="utf-8")):
        ev[(r["arm"], r["n"])] = r["event_id"]
    out = []
    for f in sorted(hidden.glob("*/*.npz")):
        arm, n = f.parent.name, f.stem
        if n.startswith("clean_"):
            continue
        z = np.load(f)
        if any(f"layer_{L}" not in z for L in layers):
            print(f"skip {f}: layers {list(z.keys())}", file=sys.stderr)
            continue
        out.append({"arm": arm, "n": n, "event_id": ev.get((arm, n), f"{arm}/{n}"), "t0": float(z["t0"]),
                    "t1": float(z["t1"]), "step_time": z["step_time"].astype(np.float32),
                    **{L: z[f"layer_{L}"].astype(np.float32) for L in layers}})
    return out


def bin_mask(c, spec):
    rel = c["step_time"] - c["t0"]
    if spec == "event":
        a, b = 0.0, max(0.4, c["t1"] - c["t0"])
    elif spec == "pre":
        a, b = -1.0, 0.0
    else:
        a, b = (float(v) for v in spec.split("-"))
    return (rel >= a) & (rel < b)


def features(clips, layer, spec, delta):
    X = []
    for c in clips:
        m = bin_mask(c, spec)
        if m.sum() == 0:
            X.append(None)
            continue
        v = c[layer][m].mean(0)
        if delta:
            base = bin_mask(c, "pre")
            v = v - (c[layer][base].mean(0) if base.sum() else 0.0)
        X.append(v)
    return X


def make_clf(C, n_train, n_feat):
    """standardise -> PCA to 256 dims (fitted on the training fold only) -> L2 logistic regression; the PCA keeps the
    fits at a few hundredths of a second on 4096-d features instead of seconds."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), PCA(n_components=min(256, n_train - 1, n_feat), random_state=0),
                         LogisticRegression(C=C, max_iter=5000))


def probe(X, y, groups, seed=0):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    aucs, baccs = [], []
    outer = GroupKFold(n_splits=5)
    for tr, te in outer.split(X, y, groups):
        best, best_c = -1.0, 0.1
        inner = GroupKFold(n_splits=3)
        for C in (0.01, 0.1, 1.0):
            s = []
            for itr, ite in inner.split(X[tr], y[tr], groups[tr]):
                clf = make_clf(C, len(itr), X.shape[1])
                clf.fit(X[tr][itr], y[tr][itr])
                s.append(roc_auc_score(y[tr][ite], clf.decision_function(X[tr][ite])))
            if np.mean(s) > best:
                best, best_c = float(np.mean(s)), C
        clf = make_clf(best_c, len(tr), X.shape[1])
        clf.fit(X[tr], y[tr])
        d = clf.decision_function(X[te])
        aucs.append(roc_auc_score(y[te], d))
        baccs.append(balanced_accuracy_score(y[te], (d > 0).astype(int)))
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(baccs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--clips", required=True, help="clips.csv of the set (arm, n, event_id)")
    ap.add_argument("--name", default="moshi")
    ap.add_argument("--layers", nargs="+", default=["16", "24", "out"])
    ap.add_argument("--bins", nargs="+", default=DEFAULT_BINS)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--no_delta", action="store_true", help="raw bin means only (default: raw and delta)")
    ap.add_argument("--shuffle_control", action="store_true", help="also fit on label-shuffled data (one shuffle)")
    ap.add_argument("--out", default=None, help="Markdown file; also writes <out>.csv")
    args = ap.parse_args()

    clips = load_clips(Path(args.hidden), Path(args.clips), args.layers)
    print(f"{len(clips)} clips with layers {args.layers}; arms: "
          + ", ".join(f"{a}={n}" for a, n in sorted(defaultdict(int, {a: sum(c['arm'] == a for c in clips) for a in {c['arm'] for c in clips}}).items())))
    rows = []
    rng = np.random.default_rng(0)
    for task in args.tasks:
        neg, pos = TASKS[task]
        sel = [c for c in clips if c["arm"] in neg + pos]
        y_all = np.array([int(c["arm"] in pos) for c in sel])
        g_all = np.array([c["event_id"] for c in sel])
        if len(set(y_all)) < 2 or len(set(g_all)) < 5:
            print(f"[{task}] skipped: {len(sel)} clips, {len(set(g_all))} events")
            continue
        for layer in args.layers:
            for spec in args.bins:
                for delta in ([False] if args.no_delta or spec == "pre" else [False, True]):
                    feats = features(sel, layer, spec, delta)
                    keep = [i for i, v in enumerate(feats) if v is not None]
                    X = np.stack([feats[i] for i in keep]); y = y_all[keep]; g = g_all[keep]
                    auc, sd, bacc = probe(X, y, g)
                    row = {"model": args.name, "task": task, "n": len(y), "pos": int(y.sum()), "layer": layer, "bin": spec,
                           "delta": int(delta), "auc": round(auc, 3), "auc_sd": round(sd, 3), "bal_acc": round(bacc, 3)}
                    if args.shuffle_control:
                        ys = rng.permutation(y)
                        row["auc_shuffled"] = round(probe(X, ys, g)[0], 3)
                    rows.append(row)
                    print(f"[{task}] layer {layer:>3} bin {spec:>5} {'delta' if delta else 'raw  '} n={len(y)} "
                          f"AUC {auc:.3f}±{sd:.3f} bal-acc {bacc:.3f}" + (f" shuffled {row['auc_shuffled']:.3f}" if args.shuffle_control else ""), flush=True)
    if args.out:
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        lines = [f"# Addressee probes on {args.name} hidden states", "",
                 "AUC (mean over 5 event-grouped folds) per task, layer and time bin relative to the event onset; "
                 "raw = bin mean, delta = bin mean minus the pre-onset second.", ""]
        for task in args.tasks:
            tr = [r for r in rows if r["task"] == task]
            if not tr:
                continue
            lines += [f"## {task} (n = {tr[0]['n']}, positives = {tr[0]['pos']})", "",
                      "| layer | " + " | ".join(args.bins) + " |", "|---|" + "---|" * len(args.bins)]
            for layer in args.layers:
                for delta in (0, 1):
                    cells = []
                    for spec in args.bins:
                        m = [r for r in tr if r["layer"] == layer and r["bin"] == spec and r["delta"] == delta]
                        cells.append(f"{m[0]['auc']:.2f}" if m else "-")
                    if any(c != "-" for c in cells):
                        lines.append(f"| {layer} {'delta' if delta else 'raw'} | " + " | ".join(cells) + " |")
            lines.append("")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"-> {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
