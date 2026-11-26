#!/usr/bin/env python3
"""Design 41.2 / 41.4: the decision-tag probabilities of a trained adapter at the tag frames of training samples, teacher-forced,
the EVENT tag and the LINE tags reported separately (the training log's tag_p_correct mixes them: it keys on token ids).

For every sample (rows of the given lists, --per_list of each): Mimi encodes the stereo wav, the trainer's Interleaver builds the
text stream (with the tags written in, as in training: "tag" and "tags"), the LM (base + fused LoRA) runs one forward pass over the
whole sample, and at each tag frame k the text logits give p(me), p(other) (softmax over the vocabulary) and whether the larger of the
two is the sample's label. Output: <out>.csv (one row per tag frame: list, path, kind, tag_type event|line, frame, label, p_correct,
p_me, p_other, chosen_ok, moved_frames) and <out>.md (per list and tag type: n, mean p_correct, share chosen correctly, by label).

ICE, GPU (moshi-ft env):
  python -I pace/scripts/tag_probe.py --lora <ckpt>/consolidated --lists $W/data/synth/train_ctx2d_v1/*.jsonl --per_list 50 --out $W/runs/tag_probe_<tag>/probe
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True, help="<checkpoint>/consolidated with lora.safetensors + config.json")
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--per_list", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--finetune_dir", default=str(Path.home() / "scratch/ece6256/moshi-finetune"))
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--token_me", type=int, default=1019)
    ap.add_argument("--token_other", type=int, default=850)
    ap.add_argument("--token_next", type=int, default=None, help="design 41.8: the third state tag (next_me)")
    ap.add_argument("--group", default="list", help="row grouping: list (default) or leaf (the tree samples' json tree.leaf)")
    ap.add_argument("--duration_sec", type=float, default=60.0)
    a = ap.parse_args()
    sys.path.insert(0, a.finetune_dir)
    import numpy as np
    import sphn
    import torch
    from finetune.data.interleaver import InterleavedTokenizer, Interleaver   # noqa: E402
    from moshi.models import loaders                                           # noqa: E402

    lora = Path(a.lora)
    ckpt = loaders.CheckpointInfo.from_hf_repo(a.hf_repo, config_path=str(lora / "config.json"), lora_weights=str(lora / "lora.safetensors"))
    mimi = ckpt.get_mimi(device="cuda")
    mimi.eval()
    lm = ckpt.get_moshi(device="cuda", dtype=torch.bfloat16, fuse_lora=True)
    lm.eval()
    spm = ckpt.get_text_tokenizer()
    inter = Interleaver(spm, mimi.frame_rate, lm.text_padding_token_id, lm.end_of_text_padding_id, lm.zero_token_id, keep_main_only=True)
    tok = InterleavedTokenizer(mimi, inter, duration_sec=a.duration_sec)
    tok.tag_frames = True            # the tags are written into the stream as in training
    rng = random.Random(a.seed)
    rows_out = []
    for lp in a.lists:
        rows = [json.loads(l) for l in Path(lp).read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(rows)
        for r in rows[: a.per_list]:
            js = json.loads(Path(r["path"]).with_suffix(".json").read_text(encoding="utf-8"))
            frames = []
            if js.get("tag"):
                frames.append(("event", int(js["tag"]["frame"]), js["tag"]["label"], 0))
            for t in js.get("tags") or []:
                frames.append(("line", int(t["frame"]), t["label"], int(t.get("moved_frames", 0))))
            if not frames:
                continue
            wav, _ = sphn.read(r["path"], sample_rate=mimi.sample_rate)
            n_max = int(a.duration_sec * mimi.sample_rate)
            with torch.no_grad():
                sample = tok(wav[..., :n_max], 0.0, r["path"])
                codes = sample.codes.to("cuda")                     # [1, K, T]
                out = lm(codes=codes, condition_tensors=None)
                lp_t = torch.log_softmax(out.text_logits[0, 0].float(), dim=-1)   # [T, V]
            T = lp_t.shape[0]
            for tag_type, k, label, moved in frames:
                if not (0 <= k < T):
                    continue
                toks = {"me": a.token_me, "other": a.token_other}
                if a.token_next is not None:
                    toks["next_me"] = a.token_next
                ps = {lab: float(lp_t[k, tid].exp()) for lab, tid in toks.items()}
                p_c = ps.get(label, 0.0)
                grp = Path(lp).name if a.group == "list" else str((js.get("tree") or {}).get("leaf", "?"))
                rows_out.append({"list": grp, "path": r["path"], "kind": r.get("kind", ""), "tag_type": tag_type, "frame": k, "label": label,
                                 "p_correct": round(p_c, 5), "p_me": round(ps["me"], 5), "p_other": round(ps["other"], 5), "p_next": round(ps.get("next_me", 0.0), 5),
                                 "chosen_ok": int(max(ps, key=ps.get) == label), "moved_frames": moved})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    by = defaultdict(list)
    for r in rows_out:
        by[(r["list"], r["tag_type"], r["label"])].append(r)
        by[(r["list"], r["tag_type"], "all")].append(r)
        by[("all lists", r["tag_type"], r["label"])].append(r)
        by[("all lists", r["tag_type"], "all")].append(r)
    L = [f"# Decision-tag probe: {lora}", "", f"{len(rows_out)} tag frames from {len({r['path'] for r in rows_out})} samples (teacher-forced; p = softmax over the vocabulary).", "",
         "| list | tag | label | n | mean p(correct) | chosen correctly | mean p(me) | mean p(other) |", "|---|---|---|---|---|---|---|---|"]
    for key in sorted(by):
        rs = by[key]
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(rs)} | {np.mean([r['p_correct'] for r in rs]):.3f} | "
                 f"{100 * np.mean([r['chosen_ok'] for r in rs]):.0f}% | {np.mean([r['p_me'] for r in rs]):.3f} | {np.mean([r['p_other'] for r in rs]):.3f} |")
    Path(str(out) + ".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
