#!/usr/bin/env python3
"""Side-talk reply-cell targets that wait for the other person (design/dialogue_test.md section 32.4, `lora_dlg_cap2_nall_s0`).
The listen target of a reply-cell sample (st_*+r_far) resumes the clean answer at event end + 3 frames, i.e. before the other
person has even begun to reply (their reply starts about 1.1 s after the event); the capability targets of section 32 make the
model wait 2 s on the no-reply cells, so after the event the two cells' targets disagree while nothing in the audio yet tells
them apart. This script rewrites the reply-cell targets: Moshi's channel is the listen target's up to its resume frame (floor
from the pause point, tag frame unchanged), then the sample's own floor until --after_reply_s past the other person's reply end
(`event.reply_end`), then the listen target's continuation from its resume frame on, shifted later by that amount and cut at the
file's end. The user channel and the file's length are unchanged; word times move with their audio; `window.end` moves with the
resume point; `listen` gets {"resume_s": the new resume, "resume_listen_s": the old one, "wait_for_reply_s": the shift} and
the json a "reply_wait" block. The rejected partners of these samples (tag "me" + the interruption response, built by
build_dpo_pairs.py) stay valid: they agree with the new preferred up to the old resume frame, and the preference window
(25 frames from the tag) now contrasts silence with speech.
Output: <dst>/data_stereo/<set>_<id>.{wav,json}; <dst>/train_dpo_st_reply.jsonl (the given rows with the new path, "neg" kept);
<dst>/reply_wait_summary.json. --check verifies the written samples (audio equal to the source before the old resume frame and
after the new one, the wait quiet, alignments ordered, no word in the wait; with --finetune_dir PAD at the tag frame and no
text token inside the wait in the trainer's stream).
  python -I synth/scripts/build_reply_wait_targets.py --list $W/configs/dpo_st_reply.jsonl --dst $W/data/synth/train_dlg_reply_wait_v1 \
      --check --finetune_dir $W/moshi-finetune [--limit 3]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dpo_pairs import set_tag, snap  # noqa: E402
from build_listen_targets import EPAD, FPS, FRAME, PAD, SR, main_words, read_wav, tile, write_wav  # noqa: E402


def build(x: np.ndarray, js: dict, after_reply_s: float, min_wait_frames: int):
    li, ev = js["listen"], js["event"]
    T = len(x)
    res0 = int(round(li["resume_s"] * FPS))
    tag_f = js["tag"]["frame"]
    res1 = int(math.ceil((ev["reply_end"] + after_reply_s) * FPS))
    res1 = max(res1, res0 + min_wait_frames)
    delta = res1 - res0
    floor = x[tag_f * FRAME: res0 * FRAME, 0]                       # the listen target's own floor between the tag and its resume
    if len(floor) < FRAME:
        floor = x[(tag_f - 1) * FRAME: res0 * FRAME, 0]
    cont = x[res0 * FRAME:, 0]
    moshi = np.concatenate([x[: res0 * FRAME, 0], tile(floor, delta * FRAME), cont])[:T]
    assert len(moshi) == T
    shift = delta / FPS
    words, dropped = [], 0
    for w in js["alignments"]:
        s = float(w[1][0])
        if s < li["resume_s"] - 1e-6:
            words.append(w)
        else:
            s2, e2 = snap(s + shift), snap(float(w[1][1]) + shift)
            if s2 < T / SR:
                words.append([w[0], [s2, min(e2, round(T / SR, 3))], w[2]])
            else:
                dropped += 1
    out = dict(js)
    out["alignments"] = words
    win = dict(js.get("window") or {})
    if "end" in win:
        win["end"] = round(min(win["end"] + shift, T / SR), 3)
    out["window"] = win
    out["listen"] = dict(li, resume_s=round(res1 / FPS, 3), resume_listen_s=li["resume_s"], wait_for_reply_s=round(shift, 3),
                         first_resumed_word_s=round(li["first_resumed_word_s"] + shift, 3) if li.get("first_resumed_word_s") is not None else None)
    out["reply_wait"] = {"design": "design/dialogue_test.md section 32.4", "reply_end_s": ev["reply_end"], "after_reply_s": after_reply_s,
                         "resume_frame_listen": res0, "resume_frame": res1, "shift_frames": delta, "words_dropped_at_end": dropped,
                         "floor_tiled_s": round(shift, 3)}
    return np.stack([moshi, x[:, 1]], axis=1), out, shift, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, help="jsonl rows of the reply-cell listen samples (path, neg, ...), e.g. configs/dpo_st_reply.jsonl")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--after_reply_s", type=float, default=0.5)
    ap.add_argument("--min_wait_frames", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    args = ap.parse_args()
    D = Path(args.dst)
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in Path(args.list).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    stats, shifts, dropped_all, out_rows, src_of = Counter(), [], [], [], {}
    for r in rows:
        p = Path(r["path"])
        js = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        if not js.get("event") or js["event"].get("reply_end") is None:
            stats["no reply_end in the json: skipped"] += 1
            continue
        if "+" not in r.get("kind", p.stem):
            stats["not a reply cell: skipped"] += 1
            continue
        x = read_wav(p)
        y, out, shift, dropped = build(x, js, args.after_reply_s, args.min_wait_frames)
        sid = f"{set_tag(str(p))}_{p.stem}"
        write_wav(D / "data_stereo" / f"{sid}.wav", y)
        (D / "data_stereo" / f"{sid}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        src_of[sid] = str(p)
        shifts.append(shift)
        dropped_all.append(dropped)
        stats["written"] += 1
        stats[f"kind {r.get('kind', '?')}"] += 1
        out_rows.append(dict(r, path=str(D / "data_stereo" / f"{sid}.wav"), path_listen=str(p)))
    (D / "train_dpo_st_reply.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out_rows), encoding="utf-8")
    q = lambda v: {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3)} if v else None
    summary = {"design": "design/dialogue_test.md section 32.4", "list": args.list, "after_reply_s": args.after_reply_s, "stats": dict(stats),
               "wait_for_reply_s": q(shifts), "words_dropped_at_end": {"samples": sum(1 for d in dropped_all if d), "words": sum(dropped_all)},
               "rule": "Moshi channel = listen target to its resume frame (event end + 3), the sample's own floor to ceil((reply_end + after_reply_s) * fps), "
                       "then the listen target from its resume frame shifted by the wait; user channel and length unchanged; window.end moves with the resume"}
    (D / "reply_wait_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    if args.check:
        check(D, src_of, args)


def check(D: Path, src_of: dict, args) -> None:
    inter = None
    if args.finetune_dir:
        sys.path.insert(0, args.finetune_dir)
        from finetune.data.interleaver import Interleaver   # noqa: E402
        from moshi.models import loaders                     # noqa: E402
        spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
        inter = Interleaver(spm, FPS, PAD, EPAD, -1, keep_main_only=True, device="cpu")
    bad, n, wait_db = Counter(), 0, []
    for sid, src in src_of.items():
        y = read_wav(D / "data_stereo" / f"{sid}.wav")
        js = json.loads((D / "data_stereo" / f"{sid}.json").read_text(encoding="utf-8"))
        x = read_wav(Path(src))
        n += 1
        rw = js["reply_wait"]
        res0, res1, tag_f = rw["resume_frame_listen"], rw["resume_frame"], js["tag"]["frame"]
        if not np.array_equal(y[:, 1], x[:, 1]):
            bad["user channel differs"] += 1
        if not np.array_equal(y[: res0 * FRAME, 0], x[: res0 * FRAME, 0]):
            bad["Moshi channel differs before the old resume frame"] += 1
        a, b = res1 * FRAME, len(y)
        m = b - a
        if m > 0 and not np.array_equal(y[a:, 0], x[res0 * FRAME: res0 * FRAME + m, 0]):
            bad["continuation differs from the source"] += 1
        seg = y[tag_f * FRAME + 200: res1 * FRAME - 200, 0]
        if len(seg) > SR // 10:
            db = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
            wait_db.append(db)
            if db > -55:
                bad["wait above -55 dBFS"] += 1
        if res1 / FPS < js["event"]["reply_end"] + args.after_reply_s - 1 / FPS:
            bad["resume before reply_end + after_reply_s"] += 1
        words = main_words(js)
        if words != sorted(words):
            bad["alignments not sorted"] += 1
        for s, e, w in words:
            if e > len(y) / SR + 1e-6 or e < s:
                bad["word outside the file"] += 1
            if js["listen"]["pause_point_s"] < s < res1 / FPS - 1e-6:
                bad["word inside the wait"] += 1
        if inter is not None:
            stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in words], len(y) / SR)[0, 0].tolist()
            if tag_f >= len(stream) or stream[tag_f] != PAD:
                bad["tag frame not PAD in the trainer's stream"] += 1
            if any(t != PAD for t in stream[tag_f + 1: res1 - 1]):
                bad["text token inside the wait"] += 1
            if res1 + 13 < len(stream) and all(t == PAD for t in stream[res1 - 1: res1 + 13]) and js["listen"].get("first_resumed_word_s") is not None:
                bad["no text token within a second after the resume frame"] += 1
    print(f"== check: {n} samples; problems {dict(bad) if bad else 'none'}" + (f"; wait level median {np.median(wait_db):.1f} dBFS (max {np.max(wait_db):.1f})" if wait_db else ""))


if __name__ == "__main__":
    main()
