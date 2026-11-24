#!/usr/bin/env python3
"""Rollouts -> training samples for the advantage-weighted branch (design/dialogue_test.md sections 30.3 / 30.5; trainer side:
pace/patches/moshi_finetune_pg.py).

Reads the scores csv of pace/scripts/rollout_score.py and the rollout dirs of pace/scripts/rollout_sample.py. Per group (one prefix,
K rollouts) the reward is --reward (a Python expression over the csv columns, as in rollout_pairs.py) and the advantage is
  --adv std  : (r - mean) / (std + 1e-6)      (GRPO's group normalisation)
  --adv mean : r - mean                        (no division: the plain group baseline)
Groups whose rewards are all equal have no signal and are skipped. Every rollout with a non-zero advantage becomes a sample:
  wav   Moshi channel = the preferred sample's up to the cut, then the rollout's decoded audio, then the preferred's own floor tiled to the
        file's end; user channel unchanged (as rollout_pairs.build_neg)
  json  alignments = the preferred's words before the cut only (the trainer's Interleaver builds the prefix text from them; the sampled
        frames come from "pg"), event / window / tag / listen / clean copied, and
        "pg": {text_tokens (the sampled text tokens of the free frames), cut_frame, n, advantage, reward, group_mean, group_std, k, seed,
               ref_logp (the sampler's temperature-1 log-prob of each sampled text token, when stored), rule, cls}
Output: <dst>/data_stereo/<id>_k<j>_pg.{wav,json}; list <dst>/train_pg_<cls>.jsonl; <dst>/pg_<cls>_summary.json.

  python -I pace/scripts/rollout_pg_samples.py --scores $W/runs/rollout_v1_nall_s0/scores.csv --roots $W/runs/rollout_v1_nall_s0/int \\
      --cls int --reward "(tag_label == 'me') + (words_window > 0)" --dst $W/data/synth/train_dlg_pg_v1 --adv std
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "synth" / "scripts"))
from rollout_pairs import reward_of, rollout_of, typed  # noqa: E402
from build_dpo_pairs import load_sample  # noqa: E402
from build_listen_targets import FPS, FRAME, SR, floor_segment, main_words, tile, write_wav  # noqa: E402


def build(xp: np.ndarray, jp: dict, meta: dict, npz: Path, cls: str, adv: float, extra: dict) -> tuple[np.ndarray, dict]:
    cut = int(meta["cut_frame"])
    T = len(xp)
    with np.load(npz) as z:
        pcm = np.asarray(z["pcm"], np.float32)
        toks = np.asarray(z["text_tokens"]).astype(int).tolist()
        logp = np.asarray(z["text_logp"], np.float32) if "text_logp" in z.files else None
    floor = floor_segment(xp[:, 0], main_words(jp), cut / FPS)
    head = xp[: cut * FRAME, 0]
    free = pcm[: max(0, T - len(head))]
    rest = T - len(head) - len(free)
    moshi = np.concatenate([head, free, tile(floor, rest) if rest > 0 else np.zeros(0, np.float32)])
    assert len(moshi) == T, (len(moshi), T)
    n = min(len(toks), len(free) // FRAME)
    js = {"alignments": [w for w in jp["alignments"] if float(w[1][0]) < cut / FPS - 1e-6], "event": jp.get("event"), "window": jp.get("window")}
    for k in ("tag", "listen", "clean"):
        if jp.get(k) is not None:
            js[k] = jp[k]
    js["pg"] = dict(extra, text_tokens=toks[:n], cut_frame=cut, n=n, advantage=round(float(adv), 5), cls=cls, k=int(meta["k"]), seed=meta.get("seed"),
                    ref_logp=[round(float(v), 4) for v in logp[:n, 0]] if logp is not None and len(logp) else None,
                    continuation_from=str(npz), free_s=round(len(free) / SR, 2), floor_tiled_s=round(max(0, rest) / SR, 2), role="rollout")
    return np.stack([moshi, xp[:, 1]], axis=1), js


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--cls", required=True, choices=["int", "st", "noans"])
    ap.add_argument("--reward", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--adv", default="std", choices=["std", "mean"])
    ap.add_argument("--limit", type=int, default=0, help="groups")
    args = ap.parse_args()
    D = Path(args.dst).resolve()
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(args.scores, encoding="utf-8")) if r["cls"] == args.cls]
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    def reward(r):
        return float(reward_of(args.reward, typed(r)))

    stats, out, adv_abs, rew = Counter(), [], [], []
    for gi, (sid, g) in enumerate(sorted(groups.items())):
        if args.limit and gi >= args.limit:
            break
        rs = [reward(r) for r in g]
        rew += rs
        mean = statistics.mean(rs)
        std = statistics.pstdev(rs)
        if std == 0:
            stats["groups without signal (all equal)"] += 1
            continue
        stats["groups used"] += 1
        meta0, _ = rollout_of(args.roots, args.cls, sid, int(g[0]["k"]))
        xp, jp = load_sample(meta0["path"])
        for r, rw in zip(g, rs):
            adv = (rw - mean) / (std + 1e-6) if args.adv == "std" else rw - mean
            if adv == 0:
                stats["rollouts at the group mean (skipped)"] += 1
                continue
            meta, npz = rollout_of(args.roots, args.cls, sid, int(r["k"]))
            x, js = build(xp, jp, meta, npz, args.cls, adv, {"reward": rw, "group_mean": round(mean, 4), "group_std": round(std, 4), "rule": args.reward, "adv_mode": args.adv})
            cid = f"{sid}_k{int(r['k'])}_pg"
            write_wav(D / "data_stereo" / f"{cid}.wav", x)
            (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
            out.append({"path": str(D / "data_stereo" / f"{cid}.wav"), "duration": round(len(x) / SR, 2), "kind": args.cls, "pair_id": sid, "k": int(r["k"]),
                        "advantage": js["pg"]["advantage"], "reward": rw, "source_path": meta["path"]})
            adv_abs.append(abs(adv))
            stats["samples written"] += 1
            stats["with ref_logp" if js["pg"]["ref_logp"] else "without ref_logp"] += 1
    with open(D / f"train_pg_{args.cls}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    summary = {"design": "design/dialogue_test.md sections 30.3 / 30.5", "cls": args.cls, "rule": args.reward, "adv": args.adv, "groups": len(groups),
               "stats": dict(stats), "reward_distribution": dict(Counter(rew)),
               "advantage_abs": {"mean": round(statistics.mean(adv_abs), 3), "max": round(max(adv_abs), 3)} if adv_abs else {},
               "positive_share": round(sum(1 for r in out if r["advantage"] > 0) / max(1, len(out)), 3)}
    (D / f"pg_{args.cls}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
