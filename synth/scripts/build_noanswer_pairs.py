#!/usr/bin/env python3
"""Rejected "stays silent" continuations for the no-event samples (design/dialogue_test.md section 28.2). Every no-event sample of
synth/scripts/build_clean_targets.py (the clean pass's own answer, no event, no tag) is the preferred continuation; this script
writes, next to it, the continuation the model must not produce: from the question's end the Moshi channel stays at its own floor
to the end of the file and the text stream is all padding (no words). The user channel is the preferred sample's throughout; both
channels are identical up to the cut (the frame of the question's end, or one frame before the first answer word when the answer
starts earlier).

The preference window starts where the two text streams first differ: the end-of-padding marker the trainer's interleaver writes one
frame before the first answer word (= floor(answer onset * fps) - 1); with --finetune_dir the frame is measured on both streams,
without it the formula is used. The frame is recorded as "dpo" {"tag_frame"} in the rejected json and, in place, in the preferred
json (the trainer's DPO patch reads it from there when a sample has no tag); the SFT window of the preferred sample ("window") is
unchanged.

Output: <dst>/data_stereo/<id>_neg_noans.{wav,json}; list <dst>/train_dpo_noans.jsonl (the preferred rows with "neg": [path]);
<dst>/noans_summary.json. --check: same length, user channel identical, Moshi identical before the cut, Moshi floor level after the
cut, no words at or after the cut, alignments inside the file, and (with --finetune_dir) the measured first differing frame equals
the recorded tag frame, the preferred stream is not all padding inside the window, the rejected stream is padding from the frame on.

  python -I synth/scripts/build_noanswer_pairs.py --list $W/data/synth/train_dlg_clean_v1/train_clean.jsonl \
      --dst $W/data/synth/train_dlg_dpo2_v1 --check --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_listen_targets import FPS, FRAME, PAD, SR, floor_segment, main_words, read_wav, tile, write_wav  # noqa: E402


def load_sample(path: str):
    p = Path(path)
    return read_wav(p), json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))


def stream(inter, js: dict, dur: float):
    words = [(w[0], (float(w[1][0]), float(w[1][1])), "SPEAKER_MAIN") for w in js["alignments"]]
    return inter.prepare_item(words, dur)[0, 0].tolist()


def first_diff(a: list, b: list) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def build_neg(xp: np.ndarray, jp: dict, frames: int, inter):
    q_end, onset = float(jp["clean"]["question_end_s"]), float(jp["clean"]["answer_onset_s"])
    f0 = int(np.floor(onset * FPS + 1e-6))                    # frame of the first answer word
    cut = max(1, min(int(round(q_end * FPS)), f0 - 1))        # Moshi identical before this frame; silent from it on
    T = len(xp)
    words = main_words(jp)
    floor = floor_segment(xp[:, 0], words, cut / FPS)
    moshi = np.concatenate([xp[: cut * FRAME, 0], tile(floor, T - cut * FRAME)])
    assert len(moshi) == T
    kept = [w for w in jp["alignments"] if float(w[1][0]) < cut / FPS - 1e-6]
    tag_f = f0 - 1
    measured = None
    if inter is not None:
        sp, sn = stream(inter, jp, T / SR), stream(inter, {"alignments": kept}, T / SR)
        measured = first_diff(sp, sn)
        tag_f = measured
    rms = float(np.sqrt(np.mean(floor ** 2)))
    js_out = {"alignments": kept, "event": None, "window": jp.get("window"), "clean": dict(jp["clean"], role="rejected"),
              "dpo": {"tag_frame": tag_f, "frames": frames, "variant": "noans", "continuation_from": None, "cut_frame": cut,
                      "formula_frame": f0 - 1, "measured_frame": measured, "floor_s": round(len(floor) / SR, 2),
                      "floor_dbfs": round(20 * float(np.log10(max(1e-9, rms))), 1), "role": "rejected"}}
    return np.stack([moshi, xp[:, 1]], axis=1), js_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, help="no-event samples (preferred): train_clean.jsonl of build_clean_targets.py")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--frames", type=int, default=25, help="recorded in the json: the DPO window is [tag frame, tag frame + frames)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None, help="moshi-finetune checkout: measure the first differing text frame with its interleaver")
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--no_pos_update", action="store_true", help="do not write the 'dpo' block into the preferred json (then the trainer gets no window)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    D = Path(args.dst).resolve()      # the lists carry absolute paths (the trainer runs from its own directory)
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in Path(args.list).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    inter = None
    if args.finetune_dir:
        sys.path.insert(0, args.finetune_dir)
        from finetune.data.interleaver import Interleaver   # noqa: E402
        from moshi.models import loaders                     # noqa: E402
        spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
        inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
    out, stats, offs, floors, lat = [], Counter(), Counter(), [], []
    for r in rows:
        xp, jp = load_sample(r["path"])
        x, j = build_neg(xp, jp, args.frames, inter)
        cid = Path(r["path"]).stem + "_neg_noans"
        write_wav(D / "data_stereo" / (cid + ".wav"), x)
        (D / "data_stereo" / (cid + ".json")).write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
        if not args.no_pos_update:
            jp["dpo"] = {"tag_frame": j["dpo"]["tag_frame"], "frames": args.frames, "variant": "noans", "role": "preferred"}
            Path(r["path"]).with_suffix(".json").write_text(json.dumps(jp, ensure_ascii=False), encoding="utf-8")
        out.append(dict(r, neg=[str(D / "data_stereo" / (cid + ".wav"))]))
        stats["pairs"] += 1
        if j["dpo"]["measured_frame"] is not None:
            offs[j["dpo"]["measured_frame"] - j["dpo"]["formula_frame"]] += 1
        floors.append(j["dpo"]["floor_dbfs"])
        lat.append((j["dpo"]["tag_frame"] + 1 - j["dpo"]["cut_frame"]) / FPS)
    with open(D / "train_dpo_noans.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    summary = {"design": "design/dialogue_test.md section 28.2", "list": args.list, "stats": dict(stats), "dpo_frames": args.frames,
               "measured_minus_formula_frame": {str(k): v for k, v in sorted(offs.items())},
               "floor_dbfs": {"median": statistics.median(floors), "max": max(floors)},
               "silence_before_first_answer_word_s": {"median": round(statistics.median(lat), 2), "p90": round(float(np.percentile(lat, 90)), 2)},
               "preferred_json_updated_in_place": not args.no_pos_update,
               "rule": "rejected = preferred up to the cut (frame of the question's end, or one frame before the first answer word if earlier), then "
                       "Moshi's own quietest second before the cut tiled to the end, no words from the cut on; user channel unchanged; length unchanged; "
                       "preference window from the first frame where the text streams differ (the end-of-padding marker before the first answer word)"}
    (D / "noans_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if args.check:
        check(out, inter)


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
            cut = jn["dpo"]["cut_frame"]
            if not np.array_equal(xn[: cut * FRAME, 0], xp[: cut * FRAME, 0]):
                bad["Moshi channel differs before the cut"] += 1
            tail = xn[cut * FRAME:, 0]
            if len(tail) and 20 * np.log10(max(1e-9, float(np.sqrt(np.mean(tail ** 2))))) > -40:
                bad["Moshi channel after the cut above -40 dBFS"] += 1
            if jp.get("dpo", {}).get("tag_frame") != jn["dpo"]["tag_frame"]:
                bad["tag frame differs between preferred and rejected json"] += 1
            words = sorted((float(w[1][0]), float(w[1][1]), w[0]) for w in jn["alignments"])
            if any(s >= cut / FPS - 1e-6 for s, _, _ in words):
                bad["word at or after the cut"] += 1
            if any(e > len(xn) / SR + 1e-6 or s < 0 for s, e, _ in words):
                bad["word outside the file"] += 1
            if inter is not None:
                sp, sn = stream(inter, jp, len(xp) / SR), stream(inter, jn, len(xn) / SR)
                tf, k = jn["dpo"]["tag_frame"], jn["dpo"]["frames"]
                if first_diff(sp, sn) != tf:
                    bad["first differing text frame is not the tag frame"] += 1
                if all(t == PAD for t in sp[tf: tf + k]):
                    bad["preferred stream all padding inside the window"] += 1
                if any(t != PAD for t in sn[tf:]):
                    bad["rejected stream not all padding from the tag frame"] += 1
    print(f"check: {n} rejected samples; problems: {dict(bad) or 'none'}")
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
