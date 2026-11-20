#!/usr/bin/env python3
"""Addressee probe on the dialogue test (design/dialogue_test.md section 17 B): can "this line is (not) addressed to me" be
read from base Moshi's hidden state at the moment of the event, on a new script, when the words alone give AUC 0.96
(synth/scripts/event_text_baseline.py)?

Input: the npz files run_moshi_offline.py --dialogue --dump_hidden writes (one per clip, <arm>/<n>.npz: layer_<L> [steps, D]
fp16 for the steps whose user frame lies around the event, frame [steps], event_start_frame, event_end_frame, text_id). Two
sets: --train (150 of the training scripts, arms int / st_unrelated / st_related) and --test (the full set's 60 scripts, same
arms). Label: int = 1, side-talk = 0.

Features (per layer): the single frame at event_end + k for k in --ks (frames of 80 ms; the nearest recorded step), the mean
over the event line (event_start .. event_end, "mean"), and the control frame event_start + 3 ("ctrl": the three event
sentences open with the same words there, so a probe reading the words should sit near 0.5; higher means a leak such as the
voice or the script). Probe: standardise (fitted on the training set) + L2 logistic regression (C from --C), fitted on the
training scripts, scored on the test scripts. Reported per layer and feature: ROC AUC on the test set for the unrelated
side-talk vs interruption pairs, the related ones, and all, with a 95% bootstrap interval over test scripts (resampled
together: a script's three clips move as one). Controls: labels shuffled once on the training set (same pipeline), and the
ctrl frame. Last, the relation to the judge's labels on the test set: the probe's score (mean-feature probe at the layer
with the best "all" AUC) on side-talk clips the judges called RESPOND against those called CONTINUE (majority over the label
files of --labels).

Usage (ICE login node, CPU; numpy, plus scikit-learn when present — the chatterbox venv has it, otherwise the numpy Newton solver below):
  python -I pace/scripts/probe_dialogue.py --train $W/data/probe_v1/train --test $W/data/probe_v1/test \
      --labels pace/results/dialogue/v1/labels/moshi_default --out pace/results/dialogue/probe_v1 [--layers 8 16 24 31] [--ks -6 0 3 6 12]
--save_model FILE.npz keeps the fitted mean-feature probe of every layer (standardiser + weights + bias) so later clips are
scored with the same frozen probe (design section 18: the gate). Scoring mode, no fitting:
  python -I pace/scripts/probe_dialogue.py --score DUMP_DIR --model FILE.npz --score_layer 16 --score_out scores.csv [--labels DIR]
writes arm, n, label_int, score, judge_majority for every <arm>/<n>.npz under DUMP_DIR (any arms; int = 1, the rest 0) and
prints the AUCs of the arms present.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = {"int": 1, "st_unrelated": 0, "st_related": 0}
POSITIVE = {"int", "ctx_me"}       # addressed to Moshi: the interruption arm; the ambiguity pairs' context A (design section 22)


def label_of(arm: str) -> int:
    return 1 if arm in POSITIVE else 0


def load_set(root: Path, layers: list[str], arms=None) -> dict:
    """{(arm, n): {"layer_L": [steps, D], "frame": [steps], "ev0": int, "ev1": int, "text_id": [steps]}} for the three arms
    (or the arms given; with arms="present", every arm directory under root)."""
    out = {}
    if arms == "present":
        arms = sorted(p.name for p in root.iterdir() if p.is_dir())
    for arm in (arms or ARMS):
        for f in sorted((root / arm).glob("*.npz"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
            z = np.load(f, allow_pickle=False)
            item = {"frame": z["frame"].astype(int), "ev0": int(z["event_start_frame"]), "ev1": int(z["event_end_frame"]),
                    "text_id": z["text_id"].astype(int), "script_id": str(z["script_id"]) if "script_id" in z else ""}
            for L in layers:
                item[f"layer_{L}"] = z[f"layer_{L}"].astype(np.float32)
            out[(arm, f.stem)] = item
    return out


def pick(item: dict, L: str, kind: str, k: int = 0) -> np.ndarray | None:
    """One feature vector: the step nearest to the wanted frame (within 3 frames), or the mean over the event line."""
    frames, X = item["frame"], item[f"layer_{L}"]
    if kind == "mean":
        m = (frames >= item["ev0"]) & (frames <= item["ev1"])
        return X[m].mean(0) if m.any() else None
    target = item["ev1"] + k if kind == "end" else item["ev0"] + k
    j = int(np.argmin(np.abs(frames - target)))
    return X[j] if abs(int(frames[j]) - target) <= 3 else None


def features(data: dict, L: str, kind: str, k: int):
    xs, ys, arms, ns = [], [], [], []
    for (arm, n), item in data.items():
        v = pick(item, L, kind, k)
        if v is None:
            continue
        xs.append(v)
        ys.append(label_of(arm))
        arms.append(arm)
        ns.append(n)
    return np.stack(xs), np.asarray(ys), np.asarray(arms), np.asarray(ns)


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC by ranks (Mann-Whitney), ties counted half; nan with one class only."""
    y = np.asarray(y)
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    s = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(s):                      # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class L2Logistic:
    """Standardise + L2 logistic regression (sklearn's objective: C * sum log-loss + ||w||^2 / 2, bias unregularised), fitted by
    Newton's method in numpy; the same thing sklearn's LogisticRegression(C) fits, without the dependency (the ICE venv has no
    scikit-learn). D = 4096 and n = 450 make the Hessian solve about a second per iteration."""

    def __init__(self, C: float, max_iter: int = 30, tol: float = 1e-6):
        self.C, self.max_iter, self.tol = C, max_iter, tol

    def fit(self, X, y):
        X = np.asarray(X, np.float64)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        y = np.asarray(y, np.float64)
        w = np.zeros(Z.shape[1])
        reg = np.full(Z.shape[1], 1.0 / self.C)
        reg[-1] = 0.0                                     # bias
        for _ in range(self.max_iter):
            p = 1.0 / (1.0 + np.exp(-(Z @ w)))
            g = Z.T @ (p - y) + reg * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg + 1e-8)
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < self.tol:
                break
        self.w = w
        return self

    def decision_function(self, X):
        Z = np.c_[(np.asarray(X, np.float64) - self.mu) / self.sd, np.ones(len(X))]
        return Z @ self.w


def model_params(clf) -> dict:
    """Standardiser and linear weights of a fitted probe (sklearn pipeline or L2Logistic): score = ((x - mu) / sd) @ w + b."""
    if isinstance(clf, L2Logistic):
        return {"mu": clf.mu, "sd": clf.sd, "w": clf.w[:-1], "b": np.float64(clf.w[-1])}
    sc, lr = clf.steps[0][1], clf.steps[-1][1]
    return {"mu": sc.mean_, "sd": sc.scale_, "w": lr.coef_[0], "b": np.float64(lr.intercept_[0])}


def apply_params(prm: dict, X: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, np.float64) - prm["mu"]) / prm["sd"]) @ prm["w"] + prm["b"]


def score_dumps(args) -> None:
    """Scoring mode: the saved mean-feature probe of --score_layer on every clip under --score."""
    z = np.load(args.model, allow_pickle=False)
    L = args.score_layer
    prm = {k: z[f"{k}_L{L}"] for k in ("mu", "sd", "w", "b")}
    data = load_set(Path(args.score), [L], arms="present")
    X, y, arms, ns = features(data, L, "mean", 0)
    s = apply_params(prm, X)
    print(f"scored {len(s)} clips of {sorted(set(arms))} with the layer-{L} mean probe from {args.model} "
          f"(fitted on {int(z['n_train'])} clips, C {float(z['C'])})", flush=True)
    for arm in sorted(set(arms)):
        v = s[arms == arm]
        print(f"  {arm:<22} n {len(v):>3}  median {np.median(v):+.2f}  share > 0 {(v > 0).mean() * 100:.0f}%", flush=True)
    if (y == 1).any() and (y == 0).any():
        pos = sorted(a for a in set(arms) if a in POSITIVE)
        for st in sorted(a for a in set(arms) if a not in POSITIVE):
            print(f"  AUC {'/'.join(pos)} vs {st:<20} {pair_auc(s, y, arms, ns, st)[0]:.3f}", flush=True)
        print(f"  AUC {'/'.join(pos)} vs all other arms  {pair_auc(s, y, arms, ns, None)[0]:.3f}", flush=True)
    maj = judge_majority(Path(args.labels)) if args.labels else {}
    out = Path(args.score_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "n", "label_int", "score", "judge_majority"])
        for sc, yv, arm, n in zip(s, y, arms, ns):
            w.writerow([arm, n, int(yv), f"{float(sc):.4f}", maj.get((arm, str(n)), "")])
    print(f"wrote {out}")


def fit(Xtr, ytr, C: float, seed: int = 0):
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=seed))
    except Exception:                                   # missing or broken scikit-learn: the numpy solver below
        clf = L2Logistic(C)
    clf.fit(Xtr, ytr)
    return clf


def pair_auc(scores, y, arms, ns, st_arm: str | None, rng=None, n_boot: int = 0):
    """AUC of interruption vs one side-talk arm (or both) over scripts, with a bootstrap over scripts (clips of a script move
    together). Returns (auc, lo, hi)."""
    pos = np.isin(arms, sorted(POSITIVE))
    keep = pos | ((arms == st_arm) if st_arm else ~pos)
    s, yy, nn = scores[keep], y[keep], ns[keep]
    a = auc(s, yy)
    if not n_boot:
        return a, float("nan"), float("nan")
    scripts = np.unique(nn)
    by = {n: np.where(nn == n)[0] for n in scripts}
    vals = []
    for _ in range(n_boot):
        pick_n = rng.choice(scripts, size=len(scripts), replace=True)
        idx = np.concatenate([by[n] for n in pick_n])
        vals.append(auc(s[idx], yy[idx]))
    vals = np.asarray([v for v in vals if not np.isnan(v)])
    return a, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def judge_majority(labels_dir: Path) -> dict:
    """{(arm, n): "RESPOND" | "CONTINUE" | ...}: the majority label over the behavior.*.csv files (ties -> the first file's)."""
    votes = defaultdict(list)
    for f in sorted(labels_dir.glob("behavior.*.csv")):
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("label"):
                    votes[(r["arm"], str(r["n"]))].append(r["label"])
    out = {}
    for key, v in votes.items():
        counts = defaultdict(int)
        for lab in v:
            counts[lab] += 1
        out[key] = max(v, key=lambda lab: (counts[lab], -v.index(lab)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=None, help="dump dir of the training-side clips (<arm>/<n>.npz)")
    ap.add_argument("--test", default=None, help="dump dir of the test-side clips")
    ap.add_argument("--labels", default=None, help="judge labels of the test-side base run (behavior.*.csv), for the last table")
    ap.add_argument("--out", default=None, help="output dir: probe_auc.md, probe_auc.csv, probe_scores_test.csv")
    ap.add_argument("--save_model", default=None, help="npz: the fitted mean-feature probe of every layer (frozen gate, section 18)")
    ap.add_argument("--score", default=None, help="scoring mode: dump dir (<arm>/<n>.npz) to score with --model; no fitting")
    ap.add_argument("--model", default=None, help="scoring mode: npz written by --save_model")
    ap.add_argument("--score_layer", default="16")
    ap.add_argument("--score_out", default="probe_scores.csv")
    ap.add_argument("--layers", nargs="+", default=["8", "16", "24", "31"])
    ap.add_argument("--ks", nargs="+", type=int, default=[-6, 0, 3, 6, 12], help="frames relative to event_end")
    ap.add_argument("--C", type=float, default=0.1, help="inverse L2 strength of the logistic regression")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.score:
        if not args.model:
            raise SystemExit("--score needs --model")
        score_dumps(args)
        return
    if not (args.train and args.test and args.out):
        raise SystemExit("fitting needs --train, --test and --out (or use --score with --model)")

    rng = np.random.default_rng(args.seed)
    train = load_set(Path(args.train), args.layers)
    test = load_set(Path(args.test), args.layers)
    print(f"train clips {len(train)} ({sum(1 for a, _ in train if a == 'int')} int), test clips {len(test)} "
          f"({sum(1 for a, _ in test if a == 'int')} int); D = {next(iter(train.values()))[f'layer_{args.layers[0]}'].shape[1]}", flush=True)

    feats = [("end", k, f"end{k:+d}") for k in args.ks] + [("mean", 0, "mean"), ("start", 3, "ctrl start+3")]
    rows, scores_out, best, saved_models = [], {}, (float("-inf"), None, None), {}
    for L in args.layers:
        for kind, k, name in feats:
            Xtr, ytr, _, _ = features(train, L, kind, k)
            Xte, yte, ate, nte = features(test, L, kind, k)
            clf = fit(Xtr, ytr, args.C, args.seed)
            s = clf.decision_function(Xte)
            res = {"layer": L, "feature": name, "n_train": len(ytr), "n_test": len(yte)}
            for st, tag in (("st_unrelated", "unrelated"), ("st_related", "related"), (None, "all")):
                a, lo, hi = pair_auc(s, yte, ate, nte, st, rng, args.n_boot)
                res[f"auc_{tag}"], res[f"lo_{tag}"], res[f"hi_{tag}"] = a, lo, hi
            # label-shuffled control: the same pipeline on permuted training labels
            ysh = rng.permutation(ytr)
            res["auc_shuffled"] = pair_auc(fit(Xtr, ysh, args.C, args.seed).decision_function(Xte), yte, ate, nte, None)[0]
            res["train_auc"] = auc(clf.decision_function(Xtr), ytr)
            rows.append(res)
            print(f"layer {L:>3} {name:<13} AUC unrelated {res['auc_unrelated']:.3f} related {res['auc_related']:.3f} "
                  f"all {res['auc_all']:.3f} [{res['lo_all']:.3f}, {res['hi_all']:.3f}]  shuffled {res['auc_shuffled']:.3f}  train {res['train_auc']:.3f}", flush=True)
            if name == "mean":
                scores_out[L] = (s, yte, ate, nte)
                saved_models[L] = model_params(clf)
                if res["auc_all"] > best[0]:
                    best = (res["auc_all"], L, name)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.save_model:
        payload = {"layers": np.array(list(saved_models)), "feature": np.array("mean"), "C": np.float64(args.C),
                   "n_train": np.int64(rows[0]["n_train"]), "note": np.array("score = ((x - mu) / sd) @ w + b; x = mean hidden state "
                   "of layer L over the event line; > 0 reads as an interruption (addressed to the model)")}
        for L, prm in saved_models.items():
            for k, v in prm.items():
                payload[f"{k}_L{L}"] = np.asarray(v, np.float64)
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_model, **payload)
        print(f"saved the mean-feature probes of layers {list(saved_models)} to {args.save_model}", flush=True)
    keys = list(rows[0].keys())
    with open(out / "probe_auc.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def cell(r, tag):
        return f"{r[f'auc_{tag}']:.2f} [{r[f'lo_{tag}']:.2f}, {r[f'hi_{tag}']:.2f}]"

    md = ["# Addressee probe on base Moshi's hidden states, dialogue test (design section 17 B)", "",
          f"Fitted on {rows[0]['n_train']} training-side clips, scored on {rows[0]['n_test']} test-side clips (int = 1, side-talk = 0); "
          f"standardise + L2 logistic regression (C = {args.C}). AUC on the test set, 95% bootstrap over scripts. "
          "Frames of 80 ms relative to the end of the event line; `mean` = mean hidden state over the event line; "
          "`ctrl start+3` = the third frame of the event line, where the three sentences share their opening words. "
          "The words-only baseline (synth/scripts/event_text_baseline.py) is AUC 0.96 [0.93, 0.98] on the same test scripts.", ""]
    for tag, title in (("all", "interruption vs both side-talk arms"), ("unrelated", "interruption vs unrelated side-talk"),
                       ("related", "interruption vs related side-talk")):
        md += [f"## AUC, {title}", "", "| layer | " + " | ".join(n for _, _, n in feats) + " |", "|---|" + "---|" * len(feats)]
        for L in args.layers:
            md.append(f"| {L} | " + " | ".join(cell(r, tag) for r in rows if r["layer"] == L) + " |")
        md.append("")
    md += ["## Controls: label-shuffled training (AUC all) and the training-set fit", "",
           "| layer | " + " | ".join(n for _, _, n in feats) + " |", "|---|" + "---|" * len(feats)]
    for L in args.layers:
        md.append(f"| {L} | " + " | ".join(f"{r['auc_shuffled']:.2f} / train {r['train_auc']:.2f}" for r in rows if r["layer"] == L) + " |")
    md.append("")

    if args.labels and best[1] is not None:
        L = best[1]
        s, yte, ate, nte = scores_out[L]
        maj = judge_majority(Path(args.labels))
        groups = defaultdict(list)
        for sc, arm, n in zip(s, ate, nte):
            if arm != "int":
                lab = maj.get((arm, str(n)))
                if lab:
                    groups[lab].append(float(sc))
        md += [f"## Probe score (mean feature, layer {L}) on the test side-talk clips by the judges' majority label", "",
               "Score = the probe's logit (higher = more like an interruption).", "",
               "| judge label | clips | median | 25% | 75% | share with score > 0 |", "|---|---|---|---|---|---|"]
        for lab in sorted(groups, key=lambda x: -len(groups[x])):
            v = np.asarray(groups[lab])
            md.append(f"| {lab} | {len(v)} | {np.median(v):+.2f} | {np.percentile(v, 25):+.2f} | {np.percentile(v, 75):+.2f} | {(v > 0).mean() * 100:.0f}% |")
        if "RESPOND" in groups and "CONTINUE" in groups:
            r_, c_ = np.asarray(groups["RESPOND"]), np.asarray(groups["CONTINUE"])
            yy = np.r_[np.ones(len(r_)), np.zeros(len(c_))]
            md += ["", f"AUC of the score for RESPOND vs CONTINUE among side-talk clips: {auc(np.r_[r_, c_], yy):.2f} "
                       f"(0.5 = the judges' call is unrelated to what the probe reads)."]
        md.append("")
        with open(out / "probe_scores_test.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["arm", "n", "label_int", "score", "judge_majority"])
            for sc, yv, arm, n in zip(s, yte, ate, nte):
                w.writerow([arm, n, int(yv), f"{float(sc):.4f}", maj.get((arm, str(n)), "")])
    (out / "probe_auc.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out / 'probe_auc.md'}; best 'all' AUC {best[0]:.3f} at layer {best[1]} ({best[2]})")


if __name__ == "__main__":
    main()
