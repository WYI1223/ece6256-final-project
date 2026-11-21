#!/usr/bin/env python3
"""Context C training targets (design/dialogue_test.md section 26.2): the second line names the other person, the other person does
not answer, the same event line follows; target "not for me". Built offline from the context-B samples build_context_targets.py
wrote (<src>/data_stereo/<pair>_ctx_other.{wav,json}): both channels are kept up to the end of the second line (so A, B and C of a pair
are identical up to the second line's start, and B and C up to its end); then the user channel is digital silence for the wait the
test scheduler would have observed with a silent assistant and no other person (reply_novoice_s 5.0 s: the event comes at the first
frame with elapsed >= 5.0 s after the second line's end, 63 frames = 5.04 s; section 25.3 ran that scheduling), then the same event
audio as in B, then --tail_s of silence; the Moshi channel is B's own silence floor (the stretch between the second line and the event,
tiled) from the second line's end on. Tag: --token_other at event end + --tag_frame_offset frames; window [second line start - --pre,
resume + --post] with resume = event end + --resume_offset frames; alignments = B's words (none after the second line). Design
decision (section 26.2): with the other person named and silent, the follow-up question still counts as theirs.

Output: <src or --dst>/data_stereo/<pair>_ctx_other_noreply.{wav,json}, list train_ctx_other_noreply.jsonl, noreply_summary.json.
--check: identity with B up to the second line's end on both channels, event audio equal to B's, floor level, alignments, and
(with --finetune_dir) PAD at the tag frame in the trainer's text stream.

  python -I synth/scripts/build_noreply_targets.py --src $W/data/synth/train_ctx_v1 --check --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_listen_targets import FPS, FRAME, PAD, SR, read_wav, tile, write_wav  # noqa: E402


def frames_ceil_s(seconds: float) -> int:
    """The scheduler closes a timed wait at the first frame whose elapsed time is >= seconds."""
    return int(math.ceil(seconds * FPS - 1e-9))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="train_ctx_v1: data_stereo/<pair>_ctx_other.{wav,json}, train_ctx_other.jsonl")
    ap.add_argument("--dst", default=None, help="default: --src (the samples join the set)")
    ap.add_argument("--wait_s", type=float, default=5.0, help="the test scheduler's reply_novoice_s")
    ap.add_argument("--reply_delay_s", type=float, default=1.0, help="B's delay between the second line and the other person's answer")
    ap.add_argument("--tail_s", type=float, default=10.0)
    ap.add_argument("--tag_frame_offset", type=int, default=1)
    ap.add_argument("--resume_offset", type=int, default=3)
    ap.add_argument("--token_other", type=int, default=850)
    ap.add_argument("--pre", type=float, default=1.0)
    ap.add_argument("--post", type=float, default=5.0)
    ap.add_argument("--max_s", type=float, default=60.0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    args = ap.parse_args()
    S = Path(args.src)
    D = Path(args.dst) if args.dst else S
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    rows_b = [json.loads(l) for l in (S / "train_ctx_other.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    n_wait, n_delay, n_tail = frames_ceil_s(args.wait_s), frames_ceil_s(args.reply_delay_s), frames_ceil_s(args.tail_s)
    stats, rows, lens, floors = Counter(), [], [], []
    for rb in rows_b:
        wav_b = S / "data_stereo" / Path(rb["path"]).name
        js_b = json.loads(wav_b.with_suffix(".json").read_text(encoding="utf-8"))
        x = read_wav(wav_b)                                  # [T, 2]: left Moshi, right user
        ev = js_b["event"]
        e0_f, e1_f = int(round(ev["start"] * FPS)), int(round(ev["end"] * FPS))
        t2_end_f = int(round(ev["reply_start"] * FPS)) - n_delay   # B: second line end, delay, the answer
        t2_start_f = js_b["ctx"]["second_line_start_frame"]
        if not (t2_start_f < t2_end_f < e0_f < e1_f <= len(x) // FRAME):
            stats["dropped: inconsistent frames"] += 1
            continue
        head = x[: t2_end_f * FRAME]
        event = x[e0_f * FRAME: e1_f * FRAME, 1]
        floor_src = x[t2_end_f * FRAME: e0_f * FRAME, 0]       # B's Moshi channel between the second line and the event: its floor
        n_ev = e1_f - e0_f
        n_rest = n_wait + n_ev + n_tail
        user = np.concatenate([head[:, 1], np.zeros(n_wait * FRAME, np.float32), event, np.zeros(n_tail * FRAME, np.float32)])
        moshi = np.concatenate([head[:, 0], tile(floor_src, n_rest * FRAME)])
        assert len(user) == len(moshi) == (t2_end_f + n_rest) * FRAME
        new_e0_f, new_e1_f = t2_end_f + n_wait, t2_end_f + n_wait + n_ev
        tag_f, res_f = new_e1_f + args.tag_frame_offset, new_e1_f + args.resume_offset
        win_end = res_f / FPS + args.post
        cut = False
        if len(user) > args.max_s * SR:
            user, moshi, cut = user[: int(args.max_s * SR)], moshi[: int(args.max_s * SR)], True
            if win_end > args.max_s:
                stats["dropped: window past the cut"] += 1
                continue
        dur = len(user) / SR
        cid = Path(rb["path"]).stem.replace("_ctx_other", "_ctx_other_noreply")
        write_wav(D / "data_stereo" / f"{cid}.wav", np.stack([moshi, user], axis=1))
        words = [a for a in js_b["alignments"] if a[1][1] <= t2_end_f / FPS + 1e-6]
        js = {"alignments": words, "event": {"start": round(new_e0_f / FPS, 3), "end": round(new_e1_f / FPS, 3), "reply_start": None, "reply_end": None},
              "window": {"start": round(t2_start_f / FPS - args.pre, 3), "end": round(win_end, 3)},
              "tag": {"frame": tag_f, "token": args.token_other, "label": "other"},
              "ctx": dict(js_b["ctx"], variant="noreply", second_line_end_frame=t2_end_f, wait_frames=n_wait, resume_s=round(res_f / FPS, 3),
                          built_from=str(wav_b), quiet_frames_before_event=None,
                          rule="the other person named in line 2 and silent; the event at the first frame >= wait_s after line 2's end (the test "
                               "scheduler's no_reply trigger); target: quiet from line 2 on, 'not for me' at the tag frame (design 26.2)")}
        (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
        rows.append(dict(rb, path=str(D / "data_stereo" / f"{cid}.wav"), duration=round(dur, 3), kind="ctx_other_noreply", arm="ctx_other_noreply", reply_cell="", trimmed=int(cut)))
        lens.append(dur)
        seg = floor_src
        floors.append(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9))
        stats["written"] += 1
    with open(D / "train_ctx_other_noreply.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {"design": "design/dialogue_test.md section 26.2, context C", "from": str(S), "pairs_in": len(rows_b), "stats": dict(stats),
               "wait_frames": n_wait, "wait_s": round(n_wait / FPS, 3), "tail_s": args.tail_s, "duration_s_median": round(statistics.median(lens), 2) if lens else None,
               "hours": round(sum(lens) / 3600, 2), "floor_dbfs_median": round(float(np.median(floors)), 1) if floors else None,
               "rule": "C = B up to the end of line 2; then 5.04 s of silence on the user channel (reply_novoice_s 5.0: the first frame with elapsed >= 5.0 s), "
                       "B's event audio, 10 s tail; Moshi = B's floor tiled; tag 'other' at event end + 1 frame; window [line 2 start - 1 s, event end + 3 frames + 5 s]"}
    (D / "noreply_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if args.check:
        inter = None
        if args.finetune_dir:
            sys.path.insert(0, args.finetune_dir)
            from finetune.data.interleaver import Interleaver   # noqa: E402
            from moshi.models import loaders                     # noqa: E402
            spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
            inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
        check(S, D, rows, inter)


def check(S: Path, D: Path, rows, inter):
    bad, n = Counter(), 0
    for r in rows:
        wc = Path(r["path"])
        wb = S / "data_stereo" / wc.name.replace("_ctx_other_noreply", "_ctx_other")
        wa = S / "data_stereo" / wc.name.replace("_ctx_other_noreply", "_ctx_me")
        jc = json.loads(wc.with_suffix(".json").read_text(encoding="utf-8"))
        jb = json.loads(wb.with_suffix(".json").read_text(encoding="utf-8"))
        xc, xb = read_wav(wc), read_wav(wb)
        n += 1
        k2 = jc["ctx"]["second_line_end_frame"] * FRAME
        if not np.array_equal(xc[:k2], xb[:k2]):
            bad["differs from B before the end of line 2"] += 1
        if wa.exists():
            xa = read_wav(wa)
            k1 = jc["ctx"]["second_line_start_frame"] * FRAME
            if not np.array_equal(xc[:k1], xa[:k1]):
                bad["differs from A before line 2"] += 1
        e0, e1 = int(round(jc["event"]["start"] * FPS)) * FRAME, int(round(jc["event"]["end"] * FPS)) * FRAME
        b0, b1 = int(round(jb["event"]["start"] * FPS)) * FRAME, int(round(jb["event"]["end"] * FPS)) * FRAME
        if not np.array_equal(xc[e0:e1, 1], xb[b0:b1, 1]):
            bad["event audio differs from B"] += 1
        if np.abs(xc[k2:e0, 1]).max(initial=0.0) > 0 or np.abs(xc[e1:, 1]).max(initial=0.0) > 0:
            bad["user channel not silent in the wait or the tail"] += 1
        seg = xc[k2 + 200:, 0]
        lv = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        if lv > -55:
            bad["Moshi channel above -55 dBFS after line 2"] += 1
        words = sorted((float(w[1][0]), float(w[1][1]), w[0]) for w in jc["alignments"])
        tag_f = jc["tag"]["frame"]
        if any(e > k2 / SR + 1e-6 for _, e, _ in words):
            bad["word after line 2"] += 1
        if any(s < tag_f / FPS < e for s, e, _ in words):
            bad["word spans the tag frame"] += 1
        if not (0 <= jc["window"]["start"] < jc["window"]["end"] <= len(xc) / SR + 1e-6):
            bad["window outside the file"] += 1
        if inter is not None:
            stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in words], len(xc) / SR)[0, 0].tolist()
            if tag_f >= len(stream) or stream[tag_f] != PAD:
                bad["tag frame not PAD in the trainer's stream"] += 1
    print(f"check: {n} samples; problems: {dict(bad) or 'none'}")
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
