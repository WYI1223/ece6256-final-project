#!/usr/bin/env python3
"""Feasibility numbers for the decision-tag training (design/dialogue_test.md section 20; task pool B5), CPU only.

1. Tag tokens: which text-token ids never occur in the training targets (Moshi's words of the 1,245 samples, tokenized and
   laid out exactly as moshi-finetune's Interleaver does) and were never emitted by base Moshi in the test runs whose
   tokens.npz are given (--emitted run roots); candidate ids are whole-word pieces (leading "▁", letters only, 4+ letters),
   listed with their pieces so two can be chosen by eye.
2. Tag position: per interruption sample the first word of the response (the first Moshi word starting after the event
   began that follows a pause of --pause_s or more, else the first word after the event's end), the tag frame = its frame
   minus --before frames; per side-talk sample of the same script the same offset from its own event end (20.2). For each:
   is the stream PAD there (the tag can go in), else the distance to the nearest PAD frame; the lag of the tag frame to the
   event's end; samples without a usable frame.
Usage (ICE login node, moshi-ft venv, HF cache offline):
  HF_HOME=$W/hf HF_HUB_OFFLINE=1 python -I pace/scripts/tag_feasibility.py --lists $W/configs/lora_dlg_fw01_s0_7169713.train.jsonl \
      $W/configs/lora_dlg_fw01_s0_7169713.train1.jsonl --finetune_dir $W/moshi-finetune \
      --emitted $W/runs/moshi_dlg_v1_default_gateA/raw $W/runs/moshi_dlg_v1_libri_default/raw
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FPS = 12.5
PAD, EPAD = 3, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--finetune_dir", required=True)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--emitted", nargs="*", default=[], help="run roots with <arm>/<n>/tokens.npz (column 0 = Moshi's text token)")
    ap.add_argument("--before", type=int, default=2, help="tag frame = first response word's frame minus this")
    ap.add_argument("--pause_s", type=float, default=0.3)
    ap.add_argument("--max_move", type=int, default=5)
    ap.add_argument("--duration_sec", type=float, default=60.0)
    args = ap.parse_args()
    sys.path.insert(0, args.finetune_dir)
    from finetune.data.interleaver import Interleaver   # noqa: E402
    from moshi.models import loaders                     # noqa: E402

    spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
    inter = Interleaver(spm, FPS, PAD, EPAD, -1, keep_main_only=True, device="cpu")
    rows = []
    for p in args.lists:
        with open(p, encoding="utf-8") as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    print(f"{len(rows)} samples from {len(args.lists)} lists", flush=True)

    used = Counter()
    streams = {}
    events = {}
    words = {}
    for r in rows:
        js = json.loads(Path(r["path"]).with_suffix(".json").read_text(encoding="utf-8"))
        dur = min(float(r["duration"]), args.duration_sec)
        al = [(a[0], (float(a[1][0]), float(a[1][1])), a[2]) for a in js["alignments"]]
        stream = inter.prepare_item(al, dur)[0, 0].tolist()
        streams[r["path"]] = stream
        events[r["path"]] = js["event"]
        main_spk = inter.main_speaker_label
        words[r["path"]] = sorted([(s, e, w) for w, (s, e), spk in al if spk == main_spk], key=lambda x: x[0])
        used.update(t for t in stream if t not in (PAD, EPAD, -1))
    print(f"distinct text tokens in the targets: {len(used)}; PAD {PAD}, EPAD {EPAD}; vocab {spm.get_piece_size()}", flush=True)

    emitted = Counter()
    n_npz = 0
    for root in args.emitted:
        for f in Path(root).glob("*/*/tokens.npz"):
            z = np.load(f)
            emitted.update(int(t) for t in z["tokens"][:, 0].tolist() if t not in (PAD, EPAD, -1))
            n_npz += 1
    print(f"Moshi's emitted text tokens in {n_npz} test clips: {len(emitted)} distinct", flush=True)

    # candidate tags: whole-word alphabetic pieces, never in the targets nor emitted
    cands = []
    for i in range(4, spm.get_piece_size()):
        if i in used or i in emitted:
            continue
        pc = spm.id_to_piece(i)
        if pc.startswith("▁") and pc[1:].isalpha() and pc[1:].isascii() and len(pc) >= 5:
            cands.append((i, pc))
    print(f"\n{len(cands)} whole-word pieces (5+ letters) never in the targets nor emitted; first 60 by id:")
    print("  " + ", ".join(f"{i}:{pc[1:]}" for i, pc in cands[:60]))
    cap = [(i, pc) for i, pc in cands if pc[1].isupper() and 6 <= len(pc) <= 9]
    print(f"\n{len(cap)} of them capitalised with 5-8 letters (proper-noun-like, unlikely in casual speech); first 60:")
    print("  " + ", ".join(f"{i}:{pc[1:]}" for i, pc in cap[:60]))
    # how rare are near-misses: the least used tokens in the targets
    print("\nleast-used target tokens (id:piece:count):", ", ".join(f"{i}:{spm.id_to_piece(i)}:{c}" for i, c in sorted(used.items(), key=lambda x: x[1])[:15]))

    # ---------------------------------------------------------------- positions
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["kind"]] = r["path"]
    lag_int, lag_st, moved_int, moved_st, nopad_int, nopad_st = [], [], [], [], 0, 0
    rule = Counter()
    before_end = Counter()
    n_int = n_st = 0
    tag_frames = {}

    def nearest_pad(stream, k):
        for d in range(0, args.max_move + 1):
            for kk in (k - d, k + d):
                if 0 <= kk < len(stream) and stream[kk] == PAD:
                    return kk, d
        return None, None

    for pid, kinds in by_pair.items():
        p_int = kinds.get("int")
        if not p_int:
            continue
        ev = events[p_int]
        ev0, ev1 = float(ev["start"]), float(ev["end"])
        ws = words[p_int]
        resp = None
        prev_end = None
        for s, e, w in ws:
            if s >= ev0 and prev_end is not None and s - prev_end >= args.pause_s:
                resp = (s, "pause"); break
            if s >= ev0 and prev_end is None:
                resp = (s, "first"); break
            prev_end = e if prev_end is None or e > prev_end else prev_end
        if resp is None:
            after = [s for s, e, w in ws if s >= ev1]
            resp = (after[0], "after_end") if after else None
        if resp is None:
            rule["no response word"] += 1
            continue
        rule[resp[1]] += 1
        n_int += 1
        f_word = int(math.floor(resp[0] * FPS))
        k = f_word - args.before
        ev1_f = int(round(ev1 * FPS))
        stream = streams[p_int]
        kk, d = nearest_pad(stream, k)
        if kk is None:
            nopad_int += 1
            continue
        moved_int.append(d)
        lag_int.append(kk - ev1_f)
        before_end["int before end" if kk < ev1_f else "int at/after end"] += 1
        tag_frames[p_int] = kk
        off = kk - ev1_f
        for kind, p_st in kinds.items():
            if kind == "int":
                continue
            n_st += 1
            ev_s = events[p_st]
            k_st = int(round(float(ev_s["end"]) * FPS)) + off
            st_stream = streams[p_st]
            kk2, d2 = nearest_pad(st_stream, k_st)
            if kk2 is None:
                nopad_st += 1
                continue
            moved_st.append(d2)
            lag_st.append(kk2 - int(round(float(ev_s["end"]) * FPS)))
            tag_frames[p_st] = kk2

    def desc(v):
        v = np.asarray(v)
        return (f"n {len(v)}, median {np.median(v):+.0f}, 10% {np.percentile(v, 10):+.0f}, 90% {np.percentile(v, 90):+.0f}, "
                f"min {v.min():+d}, max {v.max():+d}") if len(v) else "n 0"

    print(f"\nresponse word rule: {dict(rule)}")
    print(f"interruption samples with a tag frame: {len(lag_int)} / {n_int}; no PAD within {args.max_move} frames: {nopad_int}")
    print(f"  tag frame lag to event end (frames of 80 ms): {desc(lag_int)}")
    print(f"  {dict(before_end)}")
    print(f"  moved to the nearest PAD: {Counter(moved_int)} (0 = the frame was PAD already)")
    print(f"side-talk samples with a tag frame: {len(lag_st)} / {n_st}; no PAD within {args.max_move} frames: {nopad_st}")
    print(f"  tag frame lag to its own event end: {desc(lag_st)}")
    print(f"  moved: {Counter(moved_st)}")
    # what is at the tag frame's neighbours: is Moshi talking there (word tokens within +-3 frames)?
    talk_int = talk_st = 0
    for p, k in tag_frames.items():
        st = streams[p]
        near = [t for t in st[max(0, k - 3):k + 4] if t not in (PAD, EPAD, -1)]
        if p in by_pair.get(p.split("/")[-1].split("_")[0], {}).values() and p.endswith("_int.wav"):
            talk_int += bool(near)
        else:
            talk_st += bool(near)
    print(f"a word token within +-3 frames of the tag: interruption {talk_int} / {len(lag_int)}, side-talk {talk_st} / {len(lag_st)}")

    # alternative rules: R2 = first Moshi word starting at or after the event's end; R3 = a fixed frame, event end - 3, for every sample
    r2, r2_pad, r3_int, r3_st = [], Counter(), Counter(), Counter()
    for pid, kinds in by_pair.items():
        p_int = kinds.get("int")
        if not p_int:
            continue
        ev1 = float(events[p_int]["end"])
        after = [s for s, e, w in words[p_int] if s >= ev1]
        if after:
            k = int(math.floor(after[0] * FPS)) - args.before
            r2.append(k - int(round(ev1 * FPS)))
            kk, d = nearest_pad(streams[p_int], k)
            r2_pad[d if d is not None else "none"] += 1
        else:
            r2_pad["no word after the end"] += 1
        for kind, p in kinds.items():
            k3 = int(round(float(events[p]["end"]) * FPS)) - 3
            kk, d = nearest_pad(streams[p], k3)
            (r3_int if kind == "int" else r3_st)[d if d is not None else "none"] += 1
    print(f"\nR2 (first word at/after the event end, tag {args.before} frames before it): lag to event end {desc(r2)}; PAD moves {dict(r2_pad)}")
    print(f"R3 (fixed: event end - 3 frames): PAD moves interruption {dict(r3_int)}, side-talk {dict(r3_st)}")
    # how early does Moshi come back in the interruption samples: first response word relative to event start / end, seconds
    early = []
    for pid, kinds in by_pair.items():
        p_int = kinds.get("int")
        if p_int and p_int in tag_frames:
            ev = events[p_int]
            early.append(((tag_frames[p_int] + args.before) / FPS - float(ev["start"]), float(ev["end"]) - float(ev["start"])))
    e = np.asarray(early)
    print(f"interruption: response word starts {np.median(e[:, 0]):.2f} s after the event start (10% {np.percentile(e[:, 0], 10):.2f}, 90% {np.percentile(e[:, 0], 90):.2f}); "
          f"event line lasts {np.median(e[:, 1]):.2f} s (10% {np.percentile(e[:, 1], 10):.2f}, 90% {np.percentile(e[:, 1], 90):.2f}); "
          f"response before the line ends: {(e[:, 0] < e[:, 1]).mean() * 100:.0f}%")


if __name__ == "__main__":
    main()
