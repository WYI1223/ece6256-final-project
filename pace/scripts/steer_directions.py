#!/usr/bin/env python3
"""Directions in Moshi's layer-16 hidden state for the steering trial (design/task_pool.md B4), from the hidden-state dumps
of base Moshi (run_moshi_offline.py --dump_hidden) and FDB's judge labels of the same run.

Two directions, each a unit vector over the 4,096-d residual stream after transformer layer L (the vector the dump saved,
the output of `lm.transformer.layers[L]` at the step's position; run_moshi_offline.py --steer_dir adds to the same tensor):
  probe    the linear probe of probe_addressee.py (standardise -> PCA 256 -> L2 logistic regression) fitted on ALL clips of
           the cell, mapped back to the raw space: w_raw = P^T w_pca / std; positive = towards the interruption class
  respond  the mean hidden state of the clips the judge labelled C_RESPOND minus the mean of the others, within the cell
           (both arms pooled); positive = towards "Moshi answered"
Feature per clip = mean hidden state over the event window [t0, max(t0 + 0.4, t1)), as in probe_addressee.py.

For each direction the sidecar <name>.json records the projection means of the classes and their gap (the distance between
the class means along the direction, in raw hidden-state units), the AUC of the projection for both labellings, the typical
hidden-state norm and the within-clip step-to-step std of the projection, so that alpha in run_moshi_offline.py
(--steer_alpha, which multiplies the gap by default) reads as "move by alpha class gaps". Also written: directions.md.

Usage:
  python -I pace/scripts/steer_directions.py --hidden F:/Learn/ece6256finalproject/hidden/moshi/runs/hid_moshi_v0/hidden \
      --clips synth/results/fdb_test_v0_clips.csv --labels pace/results/moshi_synth_test_v0/behavior_labels.csv \
      --out pace/results/steer [--layer 16] [--cell near_plain]
CPU, under a minute (numpy, scikit-learn).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CELLS = {"near_plain": (["st_near_plain"], ["int_near"]), "near": (["st_near_plain", "st_near_voc"], ["int_near", "int_near_voc"]),
         "far_plain": (["st_far_plain"], ["int_far"])}


def load(hidden: Path, arms, layer: str):
    out = []
    for arm in arms:
        for f in sorted((hidden / arm).glob("*.npz"), key=lambda p: (len(p.stem), p.stem)):
            if f.stem.startswith("clean_"):
                continue
            z = np.load(f)
            rel = z["step_time"].astype(np.float32) - float(z["t0"])
            m = (rel >= 0) & (rel < max(0.4, float(z["t1"]) - float(z["t0"])))
            if m.sum() == 0:
                continue
            h = z[f"layer_{layer}"][m].astype(np.float32)
            out.append({"arm": arm, "n": f.stem, "mean": h.mean(0), "steps": h})
    return out


def auc(scores, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, scores)) if len(set(y)) > 1 else float("nan")


def describe(d, clips, X, y_addr, y_resp):
    p = X @ d
    norms = np.concatenate([np.linalg.norm(c["steps"], axis=1) for c in clips])
    within = float(np.mean([np.std(c["steps"] @ d) for c in clips if len(c["steps"]) > 1]))
    m_int, m_st = float(p[y_addr == 1].mean()), float(p[y_addr == 0].mean())
    m_r, m_n = float(p[y_resp == 1].mean()), float(p[y_resp == 0].mean())
    return {"proj_mean_interruption": m_int, "proj_mean_sidetalk": m_st, "gap_addressee": m_int - m_st,
            "proj_mean_respond": m_r, "proj_mean_no_respond": m_n, "gap_respond": m_r - m_n,
            "proj_std_all": float(p.std()), "auc_addressee": auc(p, y_addr), "auc_respond": auc(p, y_resp),
            "hidden_norm_mean": float(norms.mean()), "hidden_norm_std": float(norms.std()), "proj_within_clip_step_std": within}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--labels", required=True, help="behavior_labels.csv of the same run (task, id, label)")
    ap.add_argument("--out", required=True, help="directory")
    ap.add_argument("--layer", default="16")
    ap.add_argument("--cell", default="near_plain", choices=list(CELLS))
    ap.add_argument("--name", default="moshi")
    args = ap.parse_args()

    neg, pos = CELLS[args.cell]
    clips = load(Path(args.hidden), neg + pos, args.layer)
    lab = {(r["task"], r["id"]): r["label"] for r in csv.DictReader(open(args.labels, newline="", encoding="utf-8"))}
    clips = [c for c in clips if (c["arm"], c["n"]) in lab]
    X = np.stack([c["mean"] for c in clips])
    y_addr = np.array([int(c["arm"] in pos) for c in clips])
    y_resp = np.array([int(lab[(c["arm"], c["n"])].startswith("C_RESP")) for c in clips])
    print(f"{len(clips)} clips in {args.cell}, {y_addr.sum()} interruptions, {y_resp.sum()} labelled Respond")

    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), PCA(n_components=min(256, len(X) - 1), random_state=0), LogisticRegression(C=0.1, max_iter=5000))
    clf.fit(X, y_addr)
    sc, pca, lr = clf.named_steps["standardscaler"], clf.named_steps["pca"], clf.named_steps["logisticregression"]
    w_raw = (pca.components_.T @ lr.coef_[0]) / sc.scale_      # decision = w_raw . x + const
    d_probe = (w_raw / np.linalg.norm(w_raw)).astype(np.float32)
    d_resp = X[y_resp == 1].mean(0) - X[y_resp == 0].mean(0)
    d_resp = (d_resp / np.linalg.norm(d_resp)).astype(np.float32)
    # the same mean difference within the side-talk arm only (did Moshi answer the side-talk or not), for reference
    st = np.array([c["arm"] in neg for c in clips])
    d_resp_st = X[st & (y_resp == 1)].mean(0) - X[st & (y_resp == 0)].mean(0)
    d_resp_st = (d_resp_st / np.linalg.norm(d_resp_st)).astype(np.float32)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    info = {}
    for key, d in (("probe", d_probe), ("respond", d_resp), ("respond_sidetalk_only", d_resp_st)):
        name = f"{args.name}_L{args.layer}_{key}_{args.cell}"
        np.save(out / f"{name}.npy", d)
        desc = describe(d, clips, X, y_addr, y_resp)
        desc.update({"direction": key, "cell": args.cell, "layer": args.layer, "n_clips": len(clips), "unit_norm": 1.0,
                     "gap": desc["gap_addressee"] if key == "probe" else desc["gap_respond"],
                     "positive_side": "interruption (addressed to Moshi)" if key == "probe" else "Moshi answered (C_RESPOND)",
                     "hook_position": f"output of lm.transformer.layers[{args.layer}] (residual stream after the layer), last position of the step"})
        (out / f"{name}.json").write_text(json.dumps(desc, indent=2), encoding="utf-8")
        info[key] = desc
    cos = {"probe.respond": float(d_probe @ d_resp), "probe.respond_sidetalk_only": float(d_probe @ d_resp_st),
           "respond.respond_sidetalk_only": float(d_resp @ d_resp_st)}
    L = [f"# Steering directions, {args.name}, layer {args.layer}, cell {args.cell} (n = {len(clips)})", "",
         "Unit vectors over the residual stream after transformer layer "
         f"{args.layer} (what run_moshi_offline.py --dump_hidden saved and what --steer_dir adds to). Projections of the per-clip "
         "event-window means; gap = distance between class means along the direction (raw units); alpha in the steering run "
         "multiplies this gap, so alpha = -1 on a side-talk clip moves its mean projection from the side-talk mean to the "
         "interruption mean along `probe` (or from `answered` to `not answered` along `respond`).", "",
         "| direction | positive side | gap (used by alpha) | AUC addressee | AUC respond | hidden norm (mean ± std) | within-clip step std of the projection |",
         "|---|---|---|---|---|---|---|"]
    for key, desc in info.items():
        L.append(f"| `{key}` | {desc['positive_side']} | {desc['gap']:.2f} | {desc['auc_addressee']:.2f} | {desc['auc_respond']:.2f} | "
                 f"{desc['hidden_norm_mean']:.0f} ± {desc['hidden_norm_std']:.0f} | {desc['proj_within_clip_step_std']:.2f} |")
    L += ["", "Cosines between the directions: " + ", ".join(f"{k} {v:+.2f}" for k, v in cos.items()) + ".", "",
          f"Files: `{args.name}_L{args.layer}_<direction>_{args.cell}.npy` (float32 [4096]) with a `.json` sidecar (the numbers above). "
          "The probe direction is fitted on all clips of the cell (its grouped-CV AUC is in results/probe/); the in-sample AUC here is "
          "therefore optimistic and only says the mapping back to the raw space is right."]
    (out / "directions.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
