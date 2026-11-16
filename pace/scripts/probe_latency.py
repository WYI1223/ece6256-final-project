#!/usr/bin/env python3
"""Latency curve of the addressee probe (design/task_pool.md B2): how soon after the event onset does a linear read-out of
Moshi's hidden state separate same-voice side-talk from an interruption, and how much of that survives a change of verb?

For each k in --frames, the feature of a clip is the mean hidden state (one layer) over the first k LMGen steps at or after
the onset (step k consumed the audio up to (k + 1) x 80 ms, so "k frames" = the first k x 80 ms of the event, the same
convention as probe_addressee.py's bins). Probe = standardise -> PCA(256, fitted per training fold) -> L2 logistic
regression (C by inner 3-fold CV), outer GroupKFold(5) by event, as in probe_addressee.py. Reported per k and cell:
  AUC, balanced accuracy (decision function > 0), and the verb hold-out: train on interruptions whose third word is
  repeat / explain and side-talk whose third word is check / remember, test on every other verb, and the reverse
  (probe_extras.py's split), AUC and balanced accuracy of each direction.
Cells: near_plain (st_near_plain vs int_near), near (+ the vocative arms), far_plain (st_far_plain vs int_far).

Inputs: the hidden-state dumps of run_moshi_offline.py --dump_hidden (<hidden>/<arm>/<n>.npz; the local archive
F:/Learn/ece6256finalproject/ice/hid_<model>_v0.tar extracts to runs/hid_<model>_v0/hidden), the clip table
synth/results/fdb_test_v0_clips.csv (arm, n -> event_id) and synth/events/test_v0.jsonl (event texts, for the verbs).
Output: <out>.md (tables), <out>.csv (one row per cell x k x split) and <out>.png (AUC and balanced accuracy against
seconds after the onset). CPU, a few minutes per model (numpy, scikit-learn, matplotlib).

Usage:
  python -I pace/scripts/probe_latency.py --hidden F:/Learn/ece6256finalproject/hidden/moshi/runs/hid_moshi_v0/hidden \
      --clips synth/results/fdb_test_v0_clips.csv --events synth/events/test_v0.jsonl --name moshi \
      --out pace/results/probe/latency_moshi.md [--layer 16] [--frames 1 2 3 4 5 6 8 10 12 15 20 25 30 40 50]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

FRAME = 0.08
CELLS = {
    "near_plain": (["st_near_plain"], ["int_near"]),
    "near": (["st_near_plain", "st_near_voc"], ["int_near", "int_near_voc"]),
    "far_plain": (["st_far_plain"], ["int_far"]),
}
KEY = {"st_near_plain": "side_talk_plain", "st_far_plain": "side_talk_plain", "st_near_voc": "side_talk_vocative",
       "st_far_voc": "side_talk_vocative", "int_near": "interrupt", "int_far": "interrupt", "int_near_voc": "interrupt_vocative"}
INT_TRAIN = {"repeat", "explain"}
ST_TRAIN = {"check", "remember"}


def verb(text: str) -> str:
    w = text.lower().split()
    return w[2].strip(",.?!") if len(w) > 2 else ""


def load(hidden: Path, clips_csv: Path, events_jsonl: Path, layer: str, arms):
    ev_of = {(r["arm"], r["n"]): r["event_id"] for r in csv.DictReader(open(clips_csv, newline="", encoding="utf-8"))}
    events = {e["event_id"]: e for e in (json.loads(l) for l in events_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())
              if "event_id" in e}
    clips = []
    for arm in arms:
        for f in sorted((hidden / arm).glob("*.npz"), key=lambda p: (len(p.stem), p.stem)):
            if f.stem.startswith("clean_"):
                continue
            z = np.load(f)
            if f"layer_{layer}" not in z:
                print(f"skip {f}: no layer_{layer}", file=sys.stderr)
                continue
            eid = ev_of.get((arm, f.stem), f"{arm}/{f.stem}")
            text = events[eid]["texts"][KEY[arm]] if eid in events and KEY.get(arm) in events[eid].get("texts", {}) else ""
            rel = z["step_time"].astype(np.float32) - float(z["t0"])
            clips.append({"arm": arm, "n": f.stem, "event_id": eid, "verb": verb(text), "rel": rel,
                          "h": z[f"layer_{layer}"].astype(np.float32)})
    return clips


def feats(clips, k):
    X = []
    for c in clips:
        m = (c["rel"] >= 0) & (c["rel"] < k * FRAME - 1e-6)
        X.append(c["h"][m].mean(0) if m.sum() else None)
    return X


def make_clf(C, n_train, n_feat):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), PCA(n_components=min(256, n_train - 1, n_feat), random_state=0),
                         LogisticRegression(C=C, max_iter=5000))


def grouped_cv(X, y, g):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    aucs, baccs = [], []
    for tr, te in GroupKFold(5).split(X, y, g):
        best, best_c = -1.0, 0.1
        for C in (0.01, 0.1, 1.0):
            s = []
            for itr, ite in GroupKFold(3).split(X[tr], y[tr], g[tr]):
                clf = make_clf(C, len(itr), X.shape[1]).fit(X[tr][itr], y[tr][itr])
                s.append(roc_auc_score(y[tr][ite], clf.decision_function(X[tr][ite])))
            if np.mean(s) > best:
                best, best_c = float(np.mean(s)), C
        clf = make_clf(best_c, len(tr), X.shape[1]).fit(X[tr], y[tr])
        d = clf.decision_function(X[te])
        aucs.append(roc_auc_score(y[te], d))
        baccs.append(balanced_accuracy_score(y[te], (d > 0).astype(int)))
    return float(np.mean(aucs)), float(np.mean(baccs))


def verb_holdout(X, y, verbs):
    """Train on repeat / explain interruptions + check / remember side-talk, test on the other verbs; and the reverse."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    in_train = np.array([(yy == 1 and v in INT_TRAIN) or (yy == 0 and v in ST_TRAIN) for yy, v in zip(y, verbs)])
    out = []
    for tr_mask in (in_train, ~in_train):
        tr, te = np.where(tr_mask)[0], np.where(~tr_mask)[0]
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            out += [float("nan"), float("nan")]
            continue
        clf = make_clf(0.1, len(tr), X.shape[1]).fit(X[tr], y[tr])
        d = clf.decision_function(X[te])
        out += [float(roc_auc_score(y[te], d)), float(balanced_accuracy_score(y[te], (d > 0).astype(int)))]
    return out  # auc_heldout, bacc_heldout, auc_reverse, bacc_reverse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--name", default="moshi")
    ap.add_argument("--layer", default="16")
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--frames", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50])
    ap.add_argument("--out", required=True, help="Markdown path; .csv and .png written next to it")
    args = ap.parse_args()

    arms = sorted({a for c in args.cells for side in CELLS[c] for a in side})
    clips = load(Path(args.hidden), Path(args.clips), Path(args.events), args.layer, arms)
    print(f"{len(clips)} clips, layer {args.layer}, arms " + ", ".join(f"{a}={sum(c['arm'] == a for c in clips)}" for a in arms), flush=True)
    rows = []
    for cell in args.cells:
        neg, pos = CELLS[cell]
        sel = [c for c in clips if c["arm"] in neg + pos]
        y_all = np.array([int(c["arm"] in pos) for c in sel])
        g_all = np.array([c["event_id"] for c in sel])
        v_all = np.array([c["verb"] for c in sel])
        for k in args.frames:
            F = feats(sel, k)
            keep = [i for i, v in enumerate(F) if v is not None]
            X = np.stack([F[i] for i in keep]); y = y_all[keep]; g = g_all[keep]; v = v_all[keep]
            auc, bacc = grouped_cv(X, y, g)
            ho = verb_holdout(X, y, v)
            rows.append({"model": args.name, "cell": cell, "layer": args.layer, "frames": k, "seconds": round(k * FRAME, 2), "n": len(y),
                         "auc": round(auc, 3), "bal_acc": round(bacc, 3), "auc_heldout_verbs": round(ho[0], 3), "bal_acc_heldout_verbs": round(ho[1], 3),
                         "auc_reverse": round(ho[2], 3), "bal_acc_reverse": round(ho[3], 3)})
            print(f"[{cell}] k={k:2d} ({k * FRAME:.2f} s) n={len(y)} AUC {auc:.3f} bal-acc {bacc:.3f} | held-out verbs AUC {ho[0]:.3f} "
                  f"bal-acc {ho[1]:.3f} | reverse {ho[2]:.3f} / {ho[3]:.3f}", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    L = [f"# Probe latency on {args.name}, layer {args.layer}", "",
         "Feature = mean hidden state over the first k LMGen steps at or after the event onset (k x 80 ms of the event); probe as in "
         "probe_addressee.py (standardise, PCA 256, L2 logistic regression, GroupKFold(5) by event). Balanced accuracy at the probe's "
         "own threshold (decision function > 0). Verb hold-out = train on repeat / explain interruptions and check / remember "
         "side-talk, test on the other verbs (reverse = the other way round); a probe that reads the verb drops there.", ""]
    for cell in args.cells:
        tr = [r for r in rows if r["cell"] == cell]
        L += [f"## {cell} (n = {tr[0]['n']})", "",
              "| frames | seconds | AUC | balanced acc | AUC held-out verbs | bal acc held-out | AUC reverse | bal acc reverse |",
              "|---|---|---|---|---|---|---|---|"]
        for r in tr:
            L.append(f"| {r['frames']} | {r['seconds']:.2f} | {r['auc']:.2f} | {r['bal_acc']:.2f} | {r['auc_heldout_verbs']:.2f} | "
                     f"{r['bal_acc_heldout_verbs']:.2f} | {r['auc_reverse']:.2f} | {r['bal_acc_reverse']:.2f} |")
        L.append("")
    L += ["Word-level references on the same events (not recomputed here): bag of words of the event line, plain cells, grouped 5-fold: "
          "first two words 0.76, first three words 0.97-0.99, whole line 0.99 (`results/probe/lexical_baseline.md`); TF-IDF relevance to "
          "the preceding dialogue + repeat rule, Whisper transcript of the whole line: 0.88 (`../synth/results/text_relevance/asr.md`)."]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        for cell in args.cells:
            tr = [r for r in rows if r["cell"] == cell]
            xs = [r["seconds"] for r in tr]
            axes[0].plot(xs, [r["auc"] for r in tr], marker="o", ms=3, label=f"{cell}")
            axes[0].plot(xs, [r["auc_heldout_verbs"] for r in tr], ls="--", lw=1, label=f"{cell}, held-out verbs")
            axes[1].plot(xs, [r["bal_acc"] for r in tr], marker="o", ms=3, label=f"{cell}")
            axes[1].plot(xs, [r["bal_acc_heldout_verbs"] for r in tr], ls="--", lw=1, label=f"{cell}, held-out verbs")
        for ax, t in zip(axes, ("AUC", "balanced accuracy")):
            ax.axhline(0.5, color="grey", lw=0.8); ax.set_xlabel("seconds after the event onset"); ax.set_ylabel(t); ax.set_ylim(0.4, 1.02); ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{args.name}, layer {args.layer}: addressee probe against time since onset")
        fig.tight_layout()
        fig.savefig(out.with_suffix(".png"), dpi=130)
        print(f"-> {out.with_suffix('.png')}")
    except Exception as e:  # matplotlib missing or headless trouble: the tables are the deliverable
        print(f"no figure: {e}", file=sys.stderr)
    print(f"-> {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
