#!/usr/bin/env python3
"""Decision-tag targets for the step-2 training set (design/dialogue_test.md section 20, task pool B5): a copy of the set
whose <id>.json carries "tag": {"frame", "token", "rule", ...}, the frame of Moshi's text stream that moshi-finetune (with
pace/patches/moshi_finetune_tag_frames.py, data.tag_frames: true) overwrites with the tag token: --token_me on interruption
samples ("this line is for me"), --token_other on side-talk samples. The frame is a PAD frame of the stream as the trainer
lays it out (the Interleaver with keep_main_only), chosen by --rule:
  design  2 frames (--before) before the first word of Moshi's response in the interruption sample (the first word after the
          event began that follows a pause of --pause_s); the side-talk samples of the same script take the same offset from
          their own event end (the position carries no class information); a non-PAD frame moves to the nearest PAD within
          --max_move frames. Section 20.2.
  R2      the first word at or after the event's end, --before frames before it; side-talk as above.
  R3      a fixed frame for every sample, event end - --before frames (default 3), moved to the nearest PAD if needed.
Samples without a usable frame are left out of the written lists (with the design rule, an interruption sample without a frame
takes its script's side-talk samples with it). The wavs are symlinked, not copied; the two lists train_int.jsonl / train_st.jsonl
are rewritten with the new paths (lora_dialogue.sbatch TRAIN="<dst>/train_int.jsonl:1,<dst>/train_st.jsonl:1").
Usage (ICE login node, moshi-ft venv, CPU):
  HF_HOME=$W/hf HF_HUB_OFFLINE=1 python -I synth/scripts/add_tag_frames.py --src $W/data/synth/train_dlg_v1 --dst $W/data/synth/train_dlg_v1_tag \
      --lists $W/data/synth/train_dlg_v1/train_int.jsonl $W/data/synth/train_dlg_v1/train_st.jsonl --rule R3 --before 3 \
      --token_me 1019 --token_other 850 --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FPS = 12.5
PAD, EPAD = 3, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the set (data_stereo/<id>.{wav,json})")
    ap.add_argument("--dst", required=True, help="the copy with tags (json copies, wav symlinks, rewritten lists)")
    ap.add_argument("--lists", nargs="+", required=True, help="jsonl lists of the set (paths under --src)")
    ap.add_argument("--rule", choices=["design", "R2", "R3"], default="R3")
    ap.add_argument("--before", type=int, default=None, help="frames before the anchor (design / R2: 2; R3: 3)")
    ap.add_argument("--pause_s", type=float, default=0.3)
    ap.add_argument("--max_move", type=int, default=5)
    ap.add_argument("--token_me", type=int, required=True)
    ap.add_argument("--token_other", type=int, required=True)
    ap.add_argument("--duration_sec", type=float, default=60.0)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--finetune_dir", required=True)
    args = ap.parse_args()
    before = args.before if args.before is not None else (3 if args.rule == "R3" else 2)
    sys.path.insert(0, args.finetune_dir)
    from finetune.data.interleaver import Interleaver   # noqa: E402
    from moshi.models import loaders                     # noqa: E402

    spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
    for tid in (args.token_me, args.token_other):
        print(f"token {tid} = {spm.id_to_piece(tid)!r}")
    inter = Interleaver(spm, FPS, PAD, EPAD, -1, keep_main_only=True, device="cpu")
    src, dst = Path(args.src).resolve(), Path(args.dst).resolve()
    (dst / "data_stereo").mkdir(parents=True, exist_ok=True)

    rows_by_list = {}
    rows = []
    for p in args.lists:
        with open(p, encoding="utf-8") as fh:
            rs = [json.loads(l) for l in fh if l.strip()]
        rows_by_list[p] = rs
        rows += rs
    info = {}
    for r in rows:
        js = json.loads(Path(r["path"]).with_suffix(".json").read_text(encoding="utf-8"))
        al = [(a[0], (float(a[1][0]), float(a[1][1])), a[2]) for a in js["alignments"]]
        stream = inter.prepare_item(al, min(float(r["duration"]), args.duration_sec))[0, 0].tolist()
        words = sorted([(s, e) for w, (s, e), spk in al if spk == inter.main_speaker_label])
        info[r["path"]] = {"js": js, "stream": stream, "words": words, "ev": js["event"], "kind": r.get("kind", ""), "pair": r.get("pair_id", "")}

    def nearest_pad(stream, k):
        for d in range(0, args.max_move + 1):
            for kk in (k - d, k + d):
                if 0 <= kk < len(stream) and stream[kk] == PAD:
                    return kk, d
        return None, None

    by_pair = defaultdict(dict)
    for p, it in info.items():
        by_pair[it["pair"]][it["kind"]] = p
    tags = {}
    stats = Counter()
    moves = Counter()
    lags = []
    for pid, kinds in by_pair.items():
        p_int = kinds.get("int")
        offset = None
        if args.rule in ("design", "R2") and p_int:
            it = info[p_int]
            ev0, ev1 = float(it["ev"]["start"]), float(it["ev"]["end"])
            anchor = None
            if args.rule == "design":
                prev_end = None
                for s, e in it["words"]:
                    if s >= ev0 and (prev_end is None or s - prev_end >= args.pause_s):
                        anchor = s
                        break
                    prev_end = e if prev_end is None or e > prev_end else prev_end
            else:
                after = [s for s, e in it["words"] if s >= ev1]
                anchor = after[0] if after else None
            if anchor is None:
                stats["int: no anchor word"] += 1
            else:
                k, d = nearest_pad(it["stream"], int(math.floor(anchor * FPS)) - before)
                if k is None:
                    stats["int: no PAD near the anchor"] += 1
                else:
                    ev1_f = int(round(ev1 * FPS))
                    offset = k - ev1_f
                    tags[p_int] = (k, offset, d)
        for kind, p in kinds.items():
            it = info[p]
            ev1_f = int(round(float(it["ev"]["end"]) * FPS))
            if args.rule == "R3":
                k, d = nearest_pad(it["stream"], ev1_f - before)
            elif kind == "int":
                continue
            else:
                if offset is None:
                    stats["st: no interruption offset"] += 1
                    continue
                k, d = nearest_pad(it["stream"], ev1_f + offset)
            if k is None:
                stats[f"{'int' if kind == 'int' else 'st'}: no PAD near the frame"] += 1
                continue
            tags[p] = (k, k - ev1_f, d)
    for p, (k, off, d) in tags.items():
        kind = info[p]["kind"]
        stats["int tagged" if kind == "int" else "st tagged"] += 1
        moves[d] += 1
        lags.append(off)
    print(f"rule {args.rule}, before {before}: {dict(stats)}; moves to the nearest PAD {dict(sorted(moves.items()))}; "
          f"tag frame - event end frame: median {np.median(lags):+.0f}, 10% {np.percentile(lags, 10):+.0f}, 90% {np.percentile(lags, 90):+.0f}")

    # write the copy
    n_written = 0
    for p, (k, off, d) in tags.items():
        it = info[p]
        js = dict(it["js"])
        tid = args.token_me if it["kind"] == "int" else args.token_other
        js["tag"] = {"frame": k, "token": tid, "piece": spm.id_to_piece(tid), "rule": args.rule, "before": before,
                     "offset_from_event_end": off, "moved": d, "label": "me" if it["kind"] == "int" else "other"}
        name = Path(p).name
        (dst / "data_stereo" / Path(name).with_suffix(".json").name).write_text(json.dumps(js), encoding="utf-8")
        link = dst / "data_stereo" / name
        if not link.exists():
            os.symlink(Path(p).resolve(), link)
        n_written += 1
    for p, rs in rows_by_list.items():
        out = dst / Path(p).name
        kept = 0
        with open(out, "w", encoding="utf-8") as fh:
            for r in rs:
                if r["path"] in tags:
                    r2 = dict(r)
                    r2["path"] = str(dst / "data_stereo" / Path(r["path"]).name)
                    fh.write(json.dumps(r2) + "\n")
                    kept += 1
        print(f"wrote {out}: {kept} of {len(rs)} rows")
    summary = {"rule": args.rule, "before": before, "token_me": args.token_me, "token_other": args.token_other,
               "stats": dict(stats), "moves": {str(k): v for k, v in sorted(moves.items())}, "n_tagged": n_written,
               "lag_median": float(np.median(lags)), "lag_p10": float(np.percentile(lags, 10)), "lag_p90": float(np.percentile(lags, 90))}
    (dst / "tag_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{n_written} json with tags under {dst}/data_stereo (wavs symlinked); summary {dst}/tag_summary.json")


if __name__ == "__main__":
    main()
