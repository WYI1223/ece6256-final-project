#!/usr/bin/env python3
"""Design 40.6: the keep-talking pairs of the multi-condition set (mc_keep), and the three source lists for the mc_full training.

Inputs, all built before this script runs (see pace/README.md, design 40):
  --mc      <build_dialogue_train.py output>   train.jsonl rows of kinds int, st_*, st_*+r_far, bc, bkg, aside (preferred keep samples:
                                               the clean answer unchanged; json carries "target": "keep" and "tier")
  --listen  <build_listen_targets.py output>   the same samples rearranged (pause, tag, resume): --extra_st_kinds bc bkg aside; int tagged "me"
  --dpo     <build_dpo_pairs.py output>        train_dpo_int.jsonl (int pairs, variants a / b) and train_dpo_st.jsonl (tag me + the interruption response)
Rows written (absolute paths, the trainer's format: "path", "neg": [...], "duration", ...):
  <dst>/train_mc_keep.jsonl
      early / mid tier (the model is talking at the event): preferred = the keep sample (no tag; the DPO window starts at event end + 1,
          written into its json as "dpo": {"tag_frame"}), rejected = its listen rearrangement (tag "other": stop, then resume);
      late tier (the model is quiet at the event): preferred = the listen rearrangement (silence on, tag "other"), rejected = tag "me" +
          the script's interruption response placed at the resume frame (build_dpo_pairs.build_neg, variant "late").
  <dst>/train_mc_int.jsonl    = the dpo dir's train_dpo_int.jsonl (copied, for one place to point TRAIN at)
  <dst>/mc_pairs_summary.json
The st_* no-reply cells are not written (design 40.6: cap2's decline source teaches "wait 2 s, then say you cannot" there; the new scripts
have no such line). The reply cells go through build_reply_wait_targets.py separately (train_dpo_st_reply.jsonl).
--check: user channel identical between preferred and rejected, equal length, the preferred keep sample's audio equal to the clean source,
and with --finetune_dir PAD at every tag frame in the trainer's stream.

  python -I synth/scripts/build_mc_pairs.py --mc $W/data/synth/train_mc_v1_bsd --listen $W/data/synth/train_mc_v1_bsd_listen \
      --dpo $W/data/synth/train_mc_v1_bsd_dpo --dst $W/data/synth/train_mc_v1_bsd_pairs --check --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dpo_pairs import build_neg, load_sample, set_tag  # noqa: E402
from build_listen_targets import FPS, FRAME, PAD, read_wav, write_wav  # noqa: E402

KEEP_KINDS = ("bc", "bkg", "aside")


def rows_of(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", required=True)
    ap.add_argument("--listen", required=True)
    ap.add_argument("--dpo", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--token_me", type=int, default=1019)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    a = ap.parse_args()
    MC, LI, DP, D = Path(a.mc), Path(a.listen), Path(a.dpo), Path(a.dst).resolve()
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    mc_rows = rows_of(MC / "train.jsonl")
    listen_rows = rows_of(LI / "train.jsonl")       # every rearranged sample (int, st_*, and the keep kinds bc / bkg / aside)
    listen_by = {(r["pair_id"], r["kind"]): r for r in listen_rows}
    int_listen = {r["pair_id"]: r for r in listen_rows if r["kind"] == "int"}
    stats, out, problems = Counter(), [], []
    for r in mc_rows:
        if r["kind"] not in KEEP_KINDS:
            continue
        tier = r.get("tier") or ""
        li = listen_by.get((r["pair_id"], r["kind"]))
        if li is None:
            stats[f"{r['kind']}: no listen version (script dropped by the listen builder)"] += 1
            continue
        if tier != "late":
            # preferred = the keep sample itself; its json gets the DPO window start (event end + 1 frame, where the listen version has its tag)
            jp_path = Path(r["path"]).with_suffix(".json")
            jp = json.loads(jp_path.read_text(encoding="utf-8"))
            jl = json.loads(Path(li["path"]).with_suffix(".json").read_text(encoding="utf-8"))
            tag_f = int(jl["tag"]["frame"])
            # the two samples part at the listen version's pause point (event start + 0.4 s, before the tag frame): the DPO window starts
            # there, so it covers "keeps talking" against "stops" (the trainer reads the window start from the preferred sample's "dpo")
            pause_f = int(math.ceil(float(jl["listen"]["pause_point_s"]) * FPS - 1e-9))
            jp["target"] = "keep"
            jp["dpo"] = {"tag_frame": pause_f, "frames": a.frames, "variant": "keep", "role": "preferred", "rejected": li["path"], "event_tag_frame": tag_f,
                         "rule": "design 40.6: the clean answer goes on through the line; the rejected sample stops at the pause point and resumes after the line (listen rearrangement); window from the pause point"}
            jp_path.write_text(json.dumps(jp, ensure_ascii=False), encoding="utf-8")
            # the rejected sample: the listen version, but with the preferred sample's own Moshi channel up to the frame before the pause point
            # (the listen builder took that stretch from the script's st_unrelated sample, whose peak scaling can differ by a hair)
            xp, _ = load_sample(r["path"]); xl, _ = load_sample(li["path"])
            xr = xl.copy(); n_same = min(max(0, pause_f - 1) * FRAME, len(xp), len(xl)); xr[:n_same, 0] = xp[:n_same, 0]
            jl2 = dict(jl); jl2["dpo"] = {"tag_frame": pause_f, "frames": a.frames, "variant": "keep_listen", "role": "rejected", "preferred": r["path"], "continuation_from": li["path"]}
            cid = f"{set_tag(li['path'])}_{Path(li['path']).stem}_neg_keep"
            write_wav(D / "data_stereo" / f"{cid}.wav", xr)
            (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(jl2, ensure_ascii=False), encoding="utf-8")
            out.append(dict(r, neg=[str(D / "data_stereo" / f"{cid}.wav")], source="mc_keep", pair_rule="keep_vs_listen"))
            stats[f"keep pairs ({r['kind']}, {tier or 'tier?'})"] += 1
        else:
            # late tier: preferred = the listen version (quiet, tag other); rejected = tag me + the interruption response at the resume frame
            it = int_listen.get(r["pair_id"])
            if it is None:
                stats[f"{r['kind']} late: no interruption listen sample"] += 1
                continue
            xp, jp = load_sample(li["path"])
            xs, js = load_sample(it["path"])
            x, j = build_neg(xp, jp, xs, js, a.token_me, "me", "late", it["path"])
            j["dpo"]["frames"] = a.frames
            cid = f"{set_tag(li['path'])}_{Path(li['path']).stem}_neg_late"
            write_wav(D / "data_stereo" / f"{cid}.wav", x)
            (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
            out.append(dict(r, path=li["path"], neg=[str(D / "data_stereo" / f"{cid}.wav")], source="mc_keep", pair_rule="quiet_vs_respond_late"))
            stats[f"late pairs ({r['kind']})"] += 1
    (D / "train_mc_keep.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    shutil.copy2(DP / "train_dpo_int.jsonl", D / "train_mc_int.jsonl")
    n_int = len(rows_of(D / "train_mc_int.jsonl"))
    summary = {"design": "design/dialogue_test.md section 40.6", "mc": str(MC), "listen": str(LI), "dpo": str(DP), "stats": dict(stats),
               "keep_rows": len(out), "int_rows": n_int,
               "tiers": dict(Counter(r.get("tier", "") for r in out)), "kinds": dict(Counter(r["kind"] for r in out))}
    if a.check:
        inter = None
        if a.finetune_dir:
            sys.path.insert(0, a.finetune_dir)
            from finetune.data.interleaver import Interleaver   # noqa: E402
            from moshi.models import loaders                     # noqa: E402
            spm = loaders.CheckpointInfo.from_hf_repo(a.hf_repo).get_text_tokenizer()
            inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
        bad = Counter()
        for r in out:
            xp, jp = load_sample(r["path"])
            for ng in r["neg"]:
                xn, jn = load_sample(ng)
                if len(xn) != len(xp):
                    bad["length differs"] += 1
                elif not np.array_equal(xn[:, 1], xp[:, 1]):
                    bad["user channel differs"] += 1
                tf = (jn.get("tag") or {}).get("frame")
                same_until = int((jp.get("dpo") or {}).get("tag_frame", tf if tf is not None else 0))   # keep pairs part at the pause point, the others at the tag
                if tf is None:
                    bad["rejected without a tag"] += 1
                elif not np.array_equal(xn[: max(0, same_until - 1) * FRAME, 0], xp[: max(0, same_until - 1) * FRAME, 0]):   # the listen splice crossfades 2 ms into the frame before its pause point
                    bad["Moshi channel differs before the window start"] += 1
            if r["pair_rule"] == "keep_vs_listen":
                if "dpo" not in jp or jp.get("target") != "keep":
                    bad["preferred keep sample without dpo / target"] += 1
            elif (jp.get("tag") or {}).get("label") != "other":
                bad["late preferred without tag other"] += 1
            if inter is not None:
                for p, j in ((r["path"], jp),) + tuple((ng, load_sample(ng)[1]) for ng in r["neg"]):
                    tf = (j.get("tag") or {}).get("frame", (j.get("dpo") or {}).get("tag_frame"))
                    if tf is None:
                        continue
                    T = len(read_wav(Path(p))) / 24000
                    stream = inter.prepare_item([(w[0], (float(w[1][0]), float(w[1][1])), w[2]) for w in j["alignments"]], T)[0, 0].tolist()
                    if "tag" in j and (tf >= len(stream) or stream[tf] != PAD):
                        bad["tag frame not PAD in the trainer's stream"] += 1
                        problems.append(p)
        summary["check"] = {"pairs": len(out), "problems": dict(bad), "files": problems[:20]}
    (D / "mc_pairs_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
