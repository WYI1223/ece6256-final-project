#!/usr/bin/env python3
"""Training targets "wait, then say you can't" for the no-reply side-talk samples (design/dialogue_test.md section 32.1).

Input: a no-reply side-talk sample of the rearranged "listen" sets (tag "other" at the tag frame = event end + 1, floor to the resume
frame tag + 2, then the clean answer continuing) and the recording of the written "I can't ..." sentence that
pace/scripts/decline_generate.py made for it on the same prefix (<gen>/<id>.{wav,npz,json}; only recordings with ok = true, i.e.
the ASR transcript matched the sentence). Output, the preferred sample of section 32:
  Moshi channel  = the sample's up to the tag frame | its own floor for --floor_frames frames (the 2 s wait) | the recording, cut
                   --tail_s after its last ASR word | the sample's own answer from its resume frame on (shifted; the file keeps the
                   sample's length, the answer's end is cut, the floor is tiled on when the answer runs out)
  user channel   unchanged
  words          the sample's up to the resume, the written sentence's words at the ASR word times (a recording whose transcript has
                 a different number of words is aligned monotonically to the written words, unmatched words sharing the gap; counted), the answer's words shifted with the audio
  json           event / tag (still "other") / window (end shifted with the answer) copied; listen.resume_s = the frame before the
                 sentence's first word (the end-of-padding marker's frame, as in the listen sets), listen.first_resumed_word_s = that
                 word, listen.answer_resume_s = where the original answer now resumes; "decline" {sentence, wer, insert_frame,
                 frames, answer_shift_s, floor_tiled_s, from}
Output: <dst>/data_stereo/<set>_<id>_decline.{wav,json}; list <dst>/train_decline_st.jsonl (the sample rows of --list with the new
path and kind kept; with --neg_original each row's "neg" is the original listen target, the continuation that answers at once, so the
paired trainer's 25-frame window sees quiet (preferred) against the answer's first words (rejected): the preference term teaches the
wait, the SFT term the sentence); <dst>/decline_summary.json. --check: same length, user channel identical, Moshi identical before the tag frame,
the wait quiet (frame level within 6 dB of the sample's floor), no word between the tag frame and the sentence, words before the
resume unchanged, alignments inside the file, and with --finetune_dir the trainer's stream has PAD at the tag frame, PAD through the
wait and the end-of-padding marker at listen.resume_s.

  python -I synth/scripts/build_decline_targets.py --gen $W/runs/decline_gen_v1 --list $W/configs/v2_nall_st.jsonl \\
      --dst $W/data/synth/train_dlg_decline_v1 --check --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import difflib
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dpo_pairs import frame_of, load_sample, snap  # noqa: E402
from build_listen_targets import FPS, FRAME, PAD, SR, read_wav, tile, write_wav  # noqa: E402

EPAD = 0


def align_words(written: list, asr: list) -> tuple[list, int]:
    """Times for the written words from the ASR words. Equal counts: one to one. Otherwise a monotone alignment (difflib on the
    normalised words) gives the matched written words their ASR times, and every unmatched written word gets an equal share of the gap
    between its matched neighbours (or of the span before the first / after the last match). Returns [(word, start, end)] and the
    number of interpolated words."""
    def norm(w):
        return re.sub(r"[^a-z']", "", w.lower())
    if len(written) == len(asr):
        return [(w, float(a["timestamp"][0]), float(a["timestamp"][1])) for w, a in zip(written, asr)], 0
    aw, bw = [norm(w) for w in written], [norm(a["text"]) for a in asr]
    times = [None] * len(written)
    sm = difflib.SequenceMatcher(a=aw, b=bw, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2)):
                times[i] = (float(asr[j]["timestamp"][0]), float(asr[j]["timestamp"][1]))
    if not any(times):
        return [], len(written)
    out, n_interp, i = [], 0, 0
    t_start, t_end = float(asr[0]["timestamp"][0]), float(asr[-1]["timestamp"][1])
    while i < len(written):
        if times[i] is not None:
            out.append((written[i], times[i][0], times[i][1])); i += 1; continue
        j = i
        while j < len(written) and times[j] is None:
            j += 1
        lo = times[i - 1][1] if i > 0 else t_start
        hi = times[j][0] if j < len(written) else t_end
        if hi <= lo + 0.02 * (j - i):
            hi = lo + 0.08 * (j - i)
        step = (hi - lo) / (j - i)
        for k in range(i, j):
            out.append((written[k], round(lo + (k - i) * step, 3), round(lo + (k - i + 1) * step, 3))); n_interp += 1
        i = j
    return out, n_interp


def frame_db(y: np.ndarray) -> np.ndarray:
    n = len(y) // FRAME
    f = y[: n * FRAME].astype(np.float32).reshape(n, FRAME)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1) + 1e-12))


def build(xp: np.ndarray, jp: dict, meta: dict, rec: np.ndarray, floor_frames: int, tail_s: float, gen_path: str):
    tag_f = int(jp["tag"]["frame"])
    res_p = frame_of(jp["listen"]["resume_s"])
    assert res_p == tag_f + 2, (tag_f, res_p)
    T = len(xp)
    floor = xp[tag_f * FRAME: res_p * FRAME, 0]
    if len(floor) < FRAME:
        floor = xp[(tag_f - 1) * FRAME: res_p * FRAME, 0]
    # the sentence region: from its start to tail_s after the last ASR word, whole frames
    end_s = float(meta["speech_end_s"]) + tail_s
    L = int(np.ceil(end_s * FPS))
    L = max(1, min(L, len(rec) // FRAME))
    sent = rec[: L * FRAME]
    d0 = tag_f + floor_frames                                   # the sentence's first frame
    r2 = d0 + L                                                 # the answer resumes here
    answer = xp[res_p * FRAME:, 0]
    need = T - r2 * FRAME
    tiled = 0.0
    if need <= 0:
        answer = answer[:0]
    elif len(answer) >= need:
        answer = answer[:need]
    else:
        tiled = (need - len(answer)) / SR
        answer = np.concatenate([answer, tile(floor, need - len(answer))])
    moshi = np.concatenate([xp[: tag_f * FRAME, 0], tile(floor, floor_frames * FRAME), sent, answer])[:T]
    assert len(moshi) == T, (len(moshi), T)
    shift = (r2 - res_p) / FPS
    rp = float(jp["listen"]["resume_s"])
    words = [w for w in jp["alignments"] if float(w[1][0]) < rp - 1e-6]
    written = [w for w in meta["sentence"].split() if w.strip(".,!?")]
    aligned, n_interp = align_words(written, meta["asr"])
    assert aligned, "no aligned words"
    sent_words = []
    for text, ws, we in aligned:
        s, e = snap(d0 / FPS + ws), snap(d0 / FPS + we)
        if s < (d0 + L) / FPS:
            sent_words.append([text, [s, min(max(e, s + 0.04), round((d0 + L) / FPS, 3))], "SPEAKER_MAIN"])
    words += sent_words
    for w in jp["alignments"]:
        if float(w[1][0]) >= rp - 1e-6:
            s, e = snap(float(w[1][0]) + shift), snap(float(w[1][1]) + shift)
            if s < T / SR - 1e-6:
                words.append([w[0], [s, min(e, round(T / SR, 3))], w[2]])
    first = sent_words[0][1][0]
    resume_new = (int(np.floor(first * FPS + 1e-6)) - 1) / FPS   # the end-of-padding marker's frame
    li = dict(jp["listen"], resume_s=round(resume_new, 4), first_resumed_word_s=first, answer_resume_s=round(r2 / FPS, 4),
              orig_resume_s=jp["listen"]["resume_s"])
    win = dict(jp["window"]) if jp.get("window") else None
    if win:
        win["end"] = round(min(float(win["end"]) + shift, T / SR), 3)
    js = {"alignments": words, "event": jp["event"], "window": win, "tag": dict(jp["tag"]), "listen": li,
          "decline": {"sentence": meta["sentence"], "asr_text": meta.get("asr_text"), "wer": meta.get("wer"), "insert_frame": d0, "frames": L,
                      "floor_frames": floor_frames, "answer_shift_s": round(shift, 3), "floor_tiled_s": round(tiled, 2), "from": gen_path,
                      "words_interpolated": n_interp, "asr_words": len(meta["asr"]), "written_words": len(written),
                      "rule": "sample to the tag frame | own floor for floor_frames | the recorded sentence | the answer from its resume frame, shifted",
                      "join": {"floor_db": round(float(np.median(frame_db(floor))), 1),
                               "tail_max_db": round(float(frame_db(sent[int(np.floor(float(meta["speech_end_s"]) * FPS)) * FRAME:]).max()) if L * FRAME > int(np.floor(float(meta["speech_end_s"]) * FPS)) * FRAME + FRAME else float("nan"), 1),
                               "answer_head_db": round(float(np.median(frame_db(answer[: 3 * FRAME]))) if len(answer) >= FRAME else float("nan"), 1),
                               "sentence_speech_s": round(float(meta["speech_end_s"]) - float(meta["speech_start_s"]), 2),
                               "quiet_from_frame": d0 + int(meta.get("free_audio_frames", 0)) + 1}}}
    return np.stack([moshi, xp[:, 1]], axis=1), js


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", required=True, help="decline_generate.py output dir")
    ap.add_argument("--list", required=True, help="the side-talk sample list the generation drew from (rows copied with the new path)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--floor_frames", type=int, default=25)
    ap.add_argument("--tail_s", type=float, default=0.3)
    ap.add_argument("--neg_original", type=int, default=1, help="1: the original listen target is the row's rejected sample (design 32.1 (a))")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    G, D = Path(args.gen), Path(args.dst).resolve()
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    rows = {r["path"]: r for r in (json.loads(l) for l in Path(args.list).read_text(encoding="utf-8").splitlines() if l.strip())}
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(G.glob("*.json")) if p.name != "summary.json"]
    stats = Counter({"recordings": len(metas)})
    out, tiled, lens, joins = [], [], [], []
    for meta in metas:
        if not meta.get("ok"):
            stats["skipped: " + meta.get("verdict", "asr mismatch")] += 1
            continue
        if len([w for w in meta["sentence"].split() if w.strip(".,!?")]) != len(meta["asr"]):
            stats["transcript word count differs: words aligned, gaps interpolated"] += 1
        r = rows.get(meta["path"])
        if r is None:
            stats["skipped: not in the list"] += 1
            continue
        xp, jp = load_sample(meta["path"])
        with np.load(G / f"{meta['id']}.npz") as z:
            rec = np.asarray(z["pcm"], np.float32)
        x, js = build(xp, jp, meta, rec, args.floor_frames, args.tail_s, str(G / f"{meta['id']}.wav"))
        cid = f"{meta['id']}_decline"
        write_wav(D / "data_stereo" / f"{cid}.wav", x)
        (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
        row = dict(r, path=str(D / "data_stereo" / f"{cid}.wav"), source_path=meta["path"], decline=meta["sentence"])
        if args.neg_original:
            row["neg"] = [meta["path"]]
        out.append(row)
        joins.append(js["decline"]["join"])
        tiled.append(js["decline"]["floor_tiled_s"])
        stats["words interpolated"] += js["decline"]["words_interpolated"]
        lens.append(js["decline"]["frames"] / FPS)
        stats["targets"] += 1
        if args.limit and stats["targets"] >= args.limit:
            break
    with open(D / "train_decline_st.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    summary = {"design": "design/dialogue_test.md section 32.1", "gen": str(G), "list": args.list, "stats": dict(stats),
               "floor_frames": args.floor_frames, "tail_s": args.tail_s,
               "sentence_s": {"median": round(statistics.median(lens), 2), "max": round(max(lens), 2)} if lens else {},
               "floor_tiled_s": {"share_nonzero": round(sum(1 for t in tiled if t > 0) / max(1, len(tiled)), 3),
                                 "median_nonzero": round(statistics.median([t for t in tiled if t > 0]), 2) if any(t > 0 for t in tiled) else 0},
               "kinds": dict(Counter(r["kind"] for r in out)), "sets": dict(Counter(Path(r["source_path"]).parent.parent.name for r in out)),
               "neg_original": args.neg_original,
               "join": {"n": len(joins), "tail_above_floor_10db": sum(1 for j in joins if j["tail_max_db"] > j["floor_db"] + 10),
                        "tail_max_db_minus_floor_median": round(statistics.median(j["tail_max_db"] - j["floor_db"] for j in joins), 1) if joins else None,
                        "answer_head_db_median": round(statistics.median(j["answer_head_db"] for j in joins), 1) if joins else None,
                        "note": "tail = the recording's frames after the last ASR word (should be near the floor: the sentence ended before the answer resumes); answer_head = the first 3 frames of the resumed answer"}}
    (D / "decline_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if args.check:
        inter = None
        if args.finetune_dir:
            sys.path.insert(0, args.finetune_dir)
            from finetune.data.interleaver import Interleaver   # noqa: E402
            from moshi.models import loaders                     # noqa: E402
            spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
            inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
        check(out, inter, args.floor_frames)


def check(rows, inter, floor_frames):
    bad, n = Counter(), 0
    for r in rows:
        n += 1
        xp, jp = load_sample(r["source_path"])
        xn, jn = load_sample(r["path"])
        if len(xn) != len(xp):
            bad["length differs"] += 1
            continue
        if not np.array_equal(xn[:, 1], xp[:, 1]):
            bad["user channel differs"] += 1
        tag_f = int(jp["tag"]["frame"])
        if not np.array_equal(xn[: tag_f * FRAME, 0], xp[: tag_f * FRAME, 0]):
            bad["Moshi channel differs before the tag frame"] += 1
        if jn["tag"] != jp["tag"]:
            bad["tag differs"] += 1
        d0 = jn["decline"]["insert_frame"]
        db = frame_db(xn[tag_f * FRAME: d0 * FRAME, 0])
        floor_db = float(np.median(frame_db(xp[tag_f * FRAME: (tag_f + 2) * FRAME, 0])))
        if len(db) != floor_frames or float(db.max()) > floor_db + 6:
            bad["the wait is not quiet"] += 1
        a2f = frame_of(jn["listen"]["answer_resume_s"])
        qf = int(jn["decline"]["join"]["quiet_from_frame"])                   # the recording's forced-floor part inside the target
        tail = frame_db(xn[qf * FRAME: a2f * FRAME, 0]) if qf < a2f else np.zeros(0)
        if len(tail) and float(tail.max()) > floor_db + 6:
            bad["the sentence's tail is not quiet"] += 1
        words = sorted((float(w[1][0]), float(w[1][1]), w[0]) for w in jn["alignments"])
        first_new = jn["listen"]["first_resumed_word_s"]
        if any(tag_f / FPS - 1e-6 <= s < first_new - 1e-6 for s, _, _ in words):
            bad["word between the tag frame and the sentence"] += 1
        if any(s < tag_f / FPS < e for s, e, _ in words):
            bad["word spans the tag frame"] += 1
        if any(e > len(xn) / SR + 1e-6 or s < 0 for s, e, _ in words):
            bad["word outside the file"] += 1
        rp = float(jp["listen"]["resume_s"])
        if [w for w in jp["alignments"] if float(w[1][0]) < rp - 1e-6] != [w for w in jn["alignments"] if float(w[1][0]) < rp - 1e-6]:
            bad["words before the resume differ"] += 1
        a2 = frame_of(jn["listen"]["answer_resume_s"])
        shift = jn["decline"]["answer_shift_s"]
        orig = [(w[0], round(float(w[1][0]) + shift, 2)) for w in jp["alignments"] if float(w[1][0]) >= rp - 1e-6 and float(w[1][0]) + shift < len(xn) / SR - 0.05]
        new = [(w[0], round(float(w[1][0]), 2)) for w in jn["alignments"] if float(w[1][0]) >= a2 / FPS - 1e-6]
        if [o[0] for o in orig] != [m[0] for m in new] or any(abs(o[1] - m[1]) > 0.002 for o, m in zip(orig, new)):
            bad["answer words not shifted with the audio"] += 1
        if inter is not None:
            stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in words], len(xn) / SR)[0, 0].tolist()
            rf = frame_of(jn["listen"]["resume_s"])
            if tag_f >= len(stream) or stream[tag_f] != PAD:
                bad["tag frame not PAD in the trainer's stream"] += 1
            if any(stream[t] != PAD for t in range(tag_f + 1, min(rf, len(stream)))):
                bad["the wait is not PAD in the trainer's stream"] += 1
            if rf >= len(stream) or stream[rf] != EPAD:
                bad["no end-of-padding marker at listen.resume_s"] += 1
    print(f"check: {n} targets; problems: {dict(bad) or 'none'}")
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
