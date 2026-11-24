#!/usr/bin/env python3
"""Context-swapped preference pairs from the context-pair training set (design/dialogue_test.md section 31).

Every kept pair of synth/scripts/build_context_targets.py has the same event sentence after two contexts: 甲 (ctx_me: the previous
line named the assistant; target tag "me" + Moshi's response from the resume frame), 乙 (ctx_other: the previous line named a
bystander, who answered; target tag "other" + quiet) and 丙 (ctx_other_noreply, built offline: the bystander named and silent;
target as 乙). This script writes, next to each preferred sample, the continuation the model must not produce after *this* context:
  ctx_me             rejected = tag "other" + quiet from the resume frame (乙's Moshi channel from 乙's resume frame = its floor)
  ctx_other          rejected = tag "me" + 甲's response (甲's Moshi channel from 甲's resume frame, placed at 乙's resume frame)
  ctx_other_noreply  the same as ctx_other, from 丙's resume frame (--noreply_pairs 0 leaves 丙 without a rejected sample: SFT only)
Mechanics as build_dpo_pairs.build_neg (section 27.2): both channels are the preferred sample's up to its resume frame (tag frame + 2;
the tag frame keeps its floor), the continuation's word times move with its audio and are snapped off frame boundaries, the file
keeps the preferred sample's length (floor tiled on when short), the user channel is unchanged. The json copies event / window /
ctx from the preferred sample, sets "tag" (same frame, the rejected token) and adds "dpo" {tag_frame, frames, variant,
continuation_from, shift_s, floor_tiled_s, role}. Only pairs whose context_cue is --cue (default recent_addressee, "the previous line
named ...") are used; the announced pairs are left out (section 31).

Output: <dst>/data_stereo/<pair>_<kind>_neg_<me|other>.{wav,json}; lists <dst>/train_dpo_ctx_me.jsonl (甲 rows with "neg") and
<dst>/train_dpo_ctx_other.jsonl (乙 and 丙 rows with "neg", one source for the trainer); <dst>/dpo_probe_ctx.jsonl (--probe_n rows
of 甲 and of 乙 each, seed --seed, for the log-probability probe); <dst>/ctx_pairs_summary.json. --check: same length, user channel
identical, Moshi identical before the tag frame, tag frame equal and token opposite to the preferred, continuation audio equal to its
source, no word across the tag frame, words before the resume unchanged, alignments inside the file, and with --finetune_dir PAD at
the tag frame in the trainer's stream of the rejected sample.

  python -I synth/scripts/build_ctx_pairs.py --ctx_dir $W/data/synth/train_ctx_v1 --dst $W/data/synth/train_dlg_dpo3_v1 \\
      --check --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dpo_pairs import frame_of, load_sample, snap  # noqa: E402
from build_listen_targets import FPS, FRAME, PAD, SR, tile, write_wav  # noqa: E402

KINDS = ("ctx_me", "ctx_other", "ctx_other_noreply")


def resume_s(js: dict) -> float:
    """The frame from which the target continuation runs: listen.resume_s in the listen sets, ctx.resume_s in the context sets."""
    li = js.get("listen") or {}
    if li.get("resume_s") is not None:
        return float(li["resume_s"])
    return float(js["ctx"]["resume_s"])


def build_neg(xp: np.ndarray, jp: dict, xs: np.ndarray, js: dict, token: int, label: str, variant: str, src_path: str, frames: int):
    """The rejected sample: preferred up to its resume frame, then the source's Moshi channel from the source's resume frame."""
    res_p, res_s = frame_of(resume_s(jp)), frame_of(resume_s(js))
    tag_f = int(jp["tag"]["frame"])
    assert res_p == tag_f + 2, (res_p, tag_f)
    T = len(xp)
    cont = xs[res_s * FRAME:, 0]
    need = T - res_p * FRAME
    if len(cont) >= need:
        cont, tiled = cont[:need], 0.0
    else:
        floor = xp[tag_f * FRAME: res_p * FRAME, 0]
        if len(floor) < FRAME:
            floor = xp[(tag_f - 1) * FRAME: res_p * FRAME, 0]
        tiled = (need - len(cont)) / SR
        cont = np.concatenate([cont, tile(floor, need - len(cont))])
    moshi = np.concatenate([xp[: res_p * FRAME, 0], cont])
    assert len(moshi) == T
    shift = (res_p - res_s) / FPS
    rp, rs = resume_s(jp), resume_s(js)
    words = [w for w in jp["alignments"] if float(w[1][0]) < rp - 1e-6]
    for w in js["alignments"]:
        if float(w[1][0]) >= rs - 1e-6:
            s, e = snap(float(w[1][0]) + shift), snap(float(w[1][1]) + shift)
            if s < T / SR:
                words.append([w[0], [s, min(e, round(T / SR, 3))], w[2]])
    out = {"alignments": words, "event": jp["event"], "window": jp.get("window"), "tag": {"frame": tag_f, "token": token, "label": label},
           "ctx": jp.get("ctx"), "dpo": {"tag_frame": tag_f, "frames": frames, "variant": variant, "continuation_from": src_path,
                                         "shift_s": round(shift, 3), "floor_tiled_s": round(tiled, 2), "role": "rejected"}}
    return np.stack([moshi, xp[:, 1]], axis=1), out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx_dir", required=True, help="build_context_targets.py output (train_ctx_me / train_ctx_other / train_ctx_other_noreply.jsonl)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--cue", default="recent_addressee", help="context_cue of the pairs to use ('' = all)")
    ap.add_argument("--noreply_pairs", type=int, default=1, help="1: 丙 gets a rejected sample too; 0: 丙 rows are written without 'neg' (SFT only)")
    ap.add_argument("--token_me", type=int, default=1019)
    ap.add_argument("--token_other", type=int, default=850)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--probe_n", type=int, default=75, help="rows of 甲 and of 乙 each in dpo_probe_ctx.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    C, D = Path(args.ctx_dir), Path(args.dst).resolve()
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    rows = {}
    for k in KINDS:
        rs = [json.loads(l) for l in (C / f"train_{k}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rs:                                       # the noreply list of build_context_targets carries paths relative to $W: make them absolute
            if not Path(r["path"]).is_absolute():
                r["path"] = str((C.parents[2] / r["path"]).resolve())
        rows[k] = {r["pair_id"]: r for r in rs if not args.cue or r.get("context_cue") == args.cue}
    pairs = sorted(set(rows["ctx_me"]) & set(rows["ctx_other"]) & set(rows["ctx_other_noreply"]))
    if args.limit:
        pairs = pairs[: args.limit]
    stats = Counter({"pairs": len(pairs)})
    for k in KINDS:
        stats[f"{k} rows with cue"] = len(rows[k])
    out = {k: [] for k in KINDS}
    tiled = []

    def write(xp, jp, xs, js, token, label, kind, src_path):
        x, j = build_neg(xp, jp, xs, js, token, label, kind, src_path, args.frames)
        cid = f"{jp['ctx']['pair']}_{kind}_neg_{label}"
        write_wav(D / "data_stereo" / f"{cid}.wav", x)
        (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
        tiled.append(j["dpo"]["floor_tiled_s"])
        return str(D / "data_stereo" / f"{cid}.wav")

    for pid in pairs:
        r_me, r_ot, r_nr = rows["ctx_me"][pid], rows["ctx_other"][pid], rows["ctx_other_noreply"][pid]
        x_me, j_me = load_sample(r_me["path"])
        x_ot, j_ot = load_sample(r_ot["path"])
        x_nr, j_nr = load_sample(r_nr["path"])
        assert j_me["tag"]["label"] == "me" and j_ot["tag"]["label"] == "other" and j_nr["tag"]["label"] == "other", pid
        out["ctx_me"].append(dict(r_me, neg=[write(x_me, j_me, x_ot, j_ot, args.token_other, "other", "ctx_me", r_ot["path"])]))
        out["ctx_other"].append(dict(r_ot, neg=[write(x_ot, j_ot, x_me, j_me, args.token_me, "me", "ctx_other", r_me["path"])]))
        if args.noreply_pairs:
            out["ctx_other_noreply"].append(dict(r_nr, neg=[write(x_nr, j_nr, x_me, j_me, args.token_me, "me", "ctx_other_noreply", r_me["path"])]))
        else:
            out["ctx_other_noreply"].append(dict(r_nr))
        stats["rejected written"] += 3 if args.noreply_pairs else 2
    with open(D / "train_dpo_ctx_me.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in out["ctx_me"]:
            f.write(json.dumps(r) + "\n")
    with open(D / "train_dpo_ctx_other.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in out["ctx_other"] + out["ctx_other_noreply"]:
            f.write(json.dumps(r) + "\n")
    rng = random.Random(args.seed)
    probe = rng.sample(out["ctx_me"], min(args.probe_n, len(out["ctx_me"]))) + rng.sample(out["ctx_other"], min(args.probe_n, len(out["ctx_other"])))
    with open(D / "dpo_probe_ctx.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in probe:
            f.write(json.dumps(r) + "\n")
    summary = {"design": "design/dialogue_test.md section 31", "ctx_dir": str(C), "cue": args.cue, "noreply_pairs": args.noreply_pairs,
               "stats": dict(stats), "dpo_frames": args.frames, "probe_rows": len(probe),
               "floor_tiled_s": {"share_nonzero": round(sum(1 for t in tiled if t > 0) / max(1, len(tiled)), 3),
                                 "median_nonzero": round(statistics.median([t for t in tiled if t > 0]), 2) if any(t > 0 for t in tiled) else 0},
               "rule": "rejected = preferred up to its resume frame (tag frame + 2), then the other context's Moshi channel from that sample's resume "
                       "frame: ctx_me gets tag other + 乙's quiet; ctx_other and ctx_other_noreply get tag me + 甲's response; user channel and length unchanged"}
    (D / "ctx_pairs_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if args.check:
        inter = None
        if args.finetune_dir:
            sys.path.insert(0, args.finetune_dir)
            from finetune.data.interleaver import Interleaver   # noqa: E402
            from moshi.models import loaders                     # noqa: E402
            spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
            inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
        check([r for k in KINDS for r in out[k] if r.get("neg")], inter)


def check(rows, inter):
    bad, n = Counter(), 0
    for r in rows:
        xp, jp = load_sample(r["path"])
        for neg in r["neg"]:
            n += 1
            xn, jn = load_sample(neg)
            if len(xn) != len(xp):
                bad["length differs"] += 1
                continue
            if not np.array_equal(xn[:, 1], xp[:, 1]):
                bad["user channel differs"] += 1
            tag_f = int(jp["tag"]["frame"])
            if not np.array_equal(xn[: tag_f * FRAME, 0], xp[: tag_f * FRAME, 0]):
                bad["Moshi channel differs before the tag frame"] += 1
            if jn["tag"]["frame"] != tag_f:
                bad["tag frame differs"] += 1
            if jn["tag"]["token"] == jp["tag"]["token"]:
                bad["rejected tag equals the preferred tag"] += 1
            xs, js = load_sample(jn["dpo"]["continuation_from"])
            res_p, res_s = frame_of(resume_s(jp)), frame_of(resume_s(js))
            m = min(len(xn) - res_p * FRAME, len(xs) - res_s * FRAME)
            if not np.array_equal(xn[res_p * FRAME: res_p * FRAME + m, 0], xs[res_s * FRAME: res_s * FRAME + m, 0]):
                bad["continuation differs from its source"] += 1
            words = sorted((float(w[1][0]), float(w[1][1]), w[0]) for w in jn["alignments"])
            if any(s < tag_f / FPS < e for s, e, _ in words):
                bad["word spans the tag frame"] += 1
            if any(e > len(xn) / SR + 1e-6 or s < 0 for s, e, _ in words):
                bad["word outside the file"] += 1
            rp = resume_s(jp)
            if [w for w in jp["alignments"] if float(w[1][0]) < rp - 1e-6] != [w for w in jn["alignments"] if float(w[1][0]) < rp - 1e-6]:
                bad["words before the resume differ"] += 1
            if jn["dpo"]["variant"] == "ctx_me" and any(s >= rp - 1e-6 for s, _, _ in words):
                bad["ctx_me rejected has words after the resume"] += 1
            if jn["dpo"]["variant"] != "ctx_me" and not any(s >= rp - 1e-6 for s, _, _ in words):
                bad["ctx_other rejected has no response words"] += 1
            if inter is not None:
                stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in words], len(xn) / SR)[0, 0].tolist()
                if tag_f >= len(stream) or stream[tag_f] != PAD:
                    bad["tag frame not PAD in the trainer's stream"] += 1
    print(f"check: {n} rejected samples; problems: {dict(bad) or 'none'}")
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
