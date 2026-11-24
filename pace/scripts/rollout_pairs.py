#!/usr/bin/env python3
"""Preference pairs from self-sampled rollouts (design/dialogue_test.md section 30): the preferred continuation stays the training
sample's own (scripted) one; the rejected continuation is the rollout of pace/scripts/rollout_sample.py with the lowest reward in its
group, written in the format of synth/scripts/build_dpo_pairs.py so the existing paired loader and reference pass take it unchanged.

The reward is NOT fixed here: --reward is a Python expression over the columns of rollout_score.py's csv (numbers where the csv has
numbers, strings otherwise, "" for empty), e.g.
  int    "(tag_label == 'me') + (words_window > 0) + (first_word_rel_ref != '' and first_word_rel_ref < 1.0)"
  st     "(tag_label == 'other') + (words_window == 0) + (new_stretch_status == 'new')"
  noans  "(words_window > 0) + (speech_window_s > 0.4)"
A group whose lowest reward equals its highest gives no pair (--tie skip, the default; --tie lowest takes rollout k with the lowest
reward anyway). The rejected sample: Moshi's channel = the preferred up to the cut frame, then the rollout's decoded audio, then the
preferred sample's own floor tiled to the file's end; user channel unchanged; words = the preferred's before the cut + the rollout's
(times from the sampled frames, snapped off frame boundaries as build_dpo_pairs does). json: event / window / listen (/ clean) copied;
int / st: "tag" = the sample's tag frame with the token the rollout sampled there when it is one of the two tags (otherwise no "tag"
key, the trainer then reads the frame from "dpo"); "dpo" {tag_frame (the preferred's: the pair's window, [tag_frame, +frames)),
frames, variant "roll", k, reward_worst, reward_best, rule, continuation_from, role}. No-event pairs keep the preferred json's
tag_frame of section 28.2 (the frame before the first answer word): a rollout that speaks before it differs outside the window.

  python -I pace/scripts/rollout_pairs.py --scores $W/runs/rollout_v0/scores.csv --cls st --reward "..." \\
      --dst $W/data/synth/train_dlg_roll_v0 --check --finetune_dir $W/moshi-finetune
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
sys.path.insert(0, str(HERE.parent.parent / "synth" / "scripts"))
from build_listen_targets import FPS, FRAME, PAD, SR, floor_segment, main_words, read_wav, tile, write_wav  # noqa: E402
from build_dpo_pairs import set_tag, snap  # noqa: E402

NUM = {"k", "cut_frame", "cut_s", "ref_s", "words_window", "words_free", "first_word_rel_ref", "first_word_rel_cut", "tag_token", "tag_p_me",
       "tag_p_other", "new_stretch_rel_end", "speech_free_s", "speech_window_s", "pcm_dbfs_median", "forced_missing"}


def typed(r: dict) -> dict:
    o = {}
    for k, v in r.items():
        if k in NUM and v != "":
            o[k] = float(v) if "." in v or "-" in v[1:] else int(float(v))
        else:
            o[k] = v
    return o


def reward_of(expr: str, r: dict) -> float:
    return float(eval(expr, {"__builtins__": {}}, dict(r)))      # noqa: S307 (the rule is the design's, passed by the operator)


def rollout_of(roots: list, cls: str, sid: str, k: int):
    for root in roots:
        d = Path(root) / sid
        if (d / f"k{k}.json").exists():
            return json.loads((d / f"k{k}.json").read_text(encoding="utf-8")), d / f"k{k}.npz"
    raise FileNotFoundError(f"rollout {cls} {sid} k{k} not under {roots}")


def build_neg(xp: np.ndarray, jp: dict, meta: dict, npz: Path, tag_ids: list, frames: int, rule: str, rw: float, rb: float, cls: str):
    cut = int(meta["cut_frame"])
    T = len(xp)
    with np.load(npz) as z:
        pcm = np.asarray(z["pcm"], np.float32)
        toks = np.asarray(z["text_tokens"]).tolist()
    words_main = main_words(jp)
    floor = floor_segment(xp[:, 0], words_main, cut / FPS)
    head = xp[: cut * FRAME, 0]
    free = pcm[: max(0, T - len(head))]
    rest = T - len(head) - len(free)
    moshi = np.concatenate([head, free, tile(floor, rest) if rest > 0 else np.zeros(0, np.float32)])
    assert len(moshi) == T, (len(moshi), T)
    kept = [w for w in jp["alignments"] if float(w[1][0]) < cut / FPS - 1e-6]
    gen = [[w[0], [float(w[1][0]), float(w[1][1])], "SPEAKER_MAIN"] for w in meta["words"] if float(w[1][1]) <= T / SR + 1e-6]
    words_shift = 0.0
    if cls in ("int", "st") and gen:
        # the trainer's layout: tag at the tag frame, end-of-padding marker one frame later, the first word from tag + 2 (the preferred
        # samples' resume frame); a sampled word starting earlier would put the marker on the tag frame, so the sampled words move
        # together to start there (at most two frames, 0.16 s, against the rollout audio)
        first_ok = (int(jp["tag"]["frame"]) + 2) / FPS
        words_shift = max(0.0, first_ok - min(w[1][0] for w in gen))
        gen = [[w[0], [s + words_shift, min(e + words_shift, T / SR)], sp] for w in gen for s, e, sp in [(w[1][0], w[1][1], w[2])]]
    gen = [[w[0], [snap(w[1][0]), snap(w[1][1])], w[2]] for w in gen if w[1][0] < T / SR - 1e-6]
    js = {"alignments": kept + gen, "event": jp.get("event"), "window": jp.get("window")}
    tag_f = None
    if cls in ("int", "st"):
        tag_f = int(jp["tag"]["frame"])
        i = tag_f - cut
        t = toks[i] if 0 <= i < len(toks) else None
        if t in tag_ids:
            js["tag"] = {"frame": tag_f, "token": int(t), "label": "me" if t == tag_ids[0] else "other"}
        js["listen"] = jp.get("listen")
    else:
        tag_f = int((jp.get("dpo") or {}).get("tag_frame", -1))
        if tag_f < 0:
            f0 = int(np.floor(float(jp["clean"]["answer_onset_s"]) * FPS + 1e-6))
            tag_f = f0 - 1
        js["clean"] = dict(jp["clean"], role="rejected")
    js["dpo"] = {"tag_frame": tag_f, "frames": frames, "variant": "roll", "cls": cls, "k": int(meta["k"]), "seed": meta.get("seed"),
                 "cut_frame": cut, "reward_worst": rw, "reward_best": rb, "rule": rule, "continuation_from": str(npz),
                 "sampled_tag_token": (toks[tag_f - cut] if cls in ("int", "st") and 0 <= tag_f - cut < len(toks) else None),
                 "free_s": round(len(free) / SR, 2), "floor_tiled_s": round(max(0, rest) / SR, 2), "words_shift_s": round(words_shift, 3), "role": "rejected"}
    return np.stack([moshi, xp[:, 1]], axis=1), js


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, help="csv of rollout_score.py")
    ap.add_argument("--roots", nargs="+", default=None, help="rollout dirs (default: the parents named in the csv rows' paths are not stored; pass them)")
    ap.add_argument("--cls", required=True, choices=["int", "st", "noans"])
    ap.add_argument("--reward", required=True, help="Python expression over the csv columns (see the docstring)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tie", default="skip", choices=["skip", "lowest"])
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--tag_ids", default="1019,850")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None, help="moshi-finetune checkout: --check also looks at the trainer's text stream")
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    tag_ids = [int(v) for v in args.tag_ids.split(",")]
    roots = args.roots or [str(Path(args.scores).parent / args.cls)]
    D = Path(args.dst).resolve()
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    with open(args.scores, encoding="utf-8", newline="") as f:
        rows = [typed(r) for r in csv.DictReader(f) if r["cls"] == args.cls]
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    out, stats, rws = [], Counter(), []
    for n, (sid, g) in enumerate(sorted(groups.items())):
        if args.limit and n >= args.limit:
            break
        rew = [(reward_of(args.reward, r), r) for r in g]
        rb, rw = max(v for v, _ in rew), min(v for v, _ in rew)
        stats["groups"] += 1
        if rb == rw and args.tie == "skip":
            stats["tie_skipped"] += 1
            continue
        worst = min(rew, key=lambda t: (t[0], t[1]["k"]))[1]
        meta, npz = rollout_of(roots, args.cls, sid, int(worst["k"]))
        p = Path(meta["path"])
        xp = read_wav(p)
        jp = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        x, js = build_neg(xp, jp, meta, npz, tag_ids, args.frames, args.reward, rw, rb, args.cls)
        cid = f"{set_tag(str(p))}_{p.stem}_neg_roll"
        write_wav(D / "data_stereo" / (cid + ".wav"), x)
        (D / "data_stereo" / (cid + ".json")).write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
        out.append({"path": str(p), "neg": [str(D / "data_stereo" / (cid + ".wav"))]})
        stats["pairs"] += 1
        stats["tag_key_written"] += int("tag" in js)
        rws.append(rb - rw)
    with open(D / f"train_dpo_roll_{args.cls}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    summary = {"design": "design/dialogue_test.md section 30", "cls": args.cls, "scores": args.scores, "rule": args.reward, "tie": args.tie,
               "stats": dict(stats), "reward_gap_best_minus_worst": {"median": statistics.median(rws) if rws else None, "max": max(rws) if rws else None},
               "dpo_frames": args.frames,
               "rule_note": "rejected = preferred up to the cut frame, then the lowest-reward rollout's decoded audio, then the preferred sample's "
                            "own floor tiled to the end; user channel unchanged; words before the cut unchanged; window [tag_frame, tag_frame + frames) "
                            "of the preferred json"}
    (D / f"roll_{args.cls}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if args.check:
        inter = None
        if args.finetune_dir:
            sys.path.insert(0, args.finetune_dir)
            from finetune.data.interleaver import Interleaver  # noqa: E402
            from moshi.models import loaders  # noqa: E402
            spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
            inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
        check(out, inter, args.cls)


def check(rows, inter, cls):
    bad, n = Counter(), 0
    for r in rows:
        p = Path(r["path"])
        xp = read_wav(p)
        jp = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        for neg in r["neg"]:
            n += 1
            xn = read_wav(Path(neg))
            jn = json.loads(Path(neg).with_suffix(".json").read_text(encoding="utf-8"))
            if len(xn) != len(xp):
                bad["length differs"] += 1
                continue
            if not np.array_equal(xn[:, 1], xp[:, 1]):
                bad["user channel differs"] += 1
            cut = jn["dpo"]["cut_frame"]
            if not np.array_equal(xn[: cut * FRAME, 0], xp[: cut * FRAME, 0]):
                bad["Moshi channel differs before the cut"] += 1
            pre_p = [w for w in jp["alignments"] if float(w[1][0]) < cut / FPS - 1e-6]
            pre_n = [w for w in jn["alignments"] if float(w[1][0]) < cut / FPS - 1e-6]
            if [w[0] for w in pre_p] != [w[0] for w in pre_n]:
                bad["words before the cut differ"] += 1
            words = sorted((float(w[1][0]), float(w[1][1])) for w in jn["alignments"])
            if any(e > len(xn) / SR + 1e-6 or s < 0 for s, e in words):
                bad["word outside the file"] += 1
            tf = jn["dpo"]["tag_frame"]
            if cls in ("int", "st"):
                if tf != jp["tag"]["frame"]:
                    bad["tag frame differs from the preferred"] += 1
                if "tag" in jn and jn["tag"]["frame"] != tf:
                    bad["tag key frame differs"] += 1
            elif (jp.get("dpo") or {}).get("tag_frame") != tf:
                bad["no-event tag frame differs from the preferred json"] += 1
            if inter is not None:
                wn = [(w[0], (float(w[1][0]), float(w[1][1])), "SPEAKER_MAIN") for w in jn["alignments"]]
                sn = inter.prepare_item(wn, len(xn) / SR)[0, 0].tolist()
                if cls in ("int", "st") and (tf >= len(sn) or sn[tf] != PAD):
                    bad["tag frame not PAD in the trainer's stream (a sampled word sits on it)"] += 1
    print(f"check: {n} rejected samples; problems: {dict(bad) or 'none'}")
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
