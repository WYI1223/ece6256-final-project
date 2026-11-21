#!/usr/bin/env python3
"""No-event training samples (design/dialogue_test.md section 26.1): for every script of the rearranged training set, one sample in
which nothing happens after the question. The user channel is base Moshi's clean pass as it was played (greeting wait, two warm-up
turns, the question, then digital silence), the Moshi channel is that pass's own output, unchanged; no decision tag. The
frame-weight window is [question end - --pre s, answer onset + --post s] ("window" in the json; the trainer's tag patch reads it),
so the weighted part covers the question's end and the first seconds of the answer, as the event samples' window covers the event
and the first seconds after it. Everything else keeps weight FW_OUT. A pass that ended (1.2 s after Moshi's last word) before answer
onset + --post gets zeros appended on both channels up to there, the side-talk samples' convention for "finished, then silence".

Inputs: the clean passes of run_moshi_offline.py --dialogue (<run>/raw/clean/<n>/{input.wav, output.wav, timeline.json}) of one or
more sets, and the interruption list of the training that defines the scripts (its rows' paths tell the set apart: --set
<name>=<run root>=<substring of the list path>). Samples: <dst>/data_stereo/<set>_p<n>_clean.{wav,json} (PCM16 stereo, left Moshi,
right user; json: alignments from the pass's text stream, "event": null, "window", "clean" {...}); list <dst>/train_clean.jsonl
(path, duration, pair_id, kind "clean", script_id, n, arm "clean", set, trimmed); <dst>/clean_summary.json. --path_root rewrites the
list's paths to where the set will live (the ICE path when built elsewhere). --check re-reads every sample: channels equal their
sources, the user channel is digital silence from the question's end on, alignments sorted and inside the file, window inside.

  python -I synth/scripts/build_clean_targets.py --list configs/v2_nall_int.jsonl \
      --set v1=<runs>/moshi_dlg_train_v1_default/raw=train_dlg_v1_listen --set v2=<runs>/moshi_dlg_train_v2_default/raw=train_dlg_v2_listen \
      --dst <out>/train_dlg_clean_v1 --path_root /storage/ice1/5/1/wsun377/ece6256/data/synth/train_dlg_clean_v1 --check
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import wave
from collections import Counter
from pathlib import Path

import numpy as np

SR = 24000
FRAME = 1920


def read_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2, (path, w.getparams())
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels())[:, 0]
    return x.astype(np.float32) / 32768.0


def write_stereo(path: Path, left: np.ndarray, right: np.ndarray) -> None:
    y = np.stack([left, right], axis=1)
    y = np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(y.tobytes())


def read_stereo(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
    return x.astype(np.float32) / 32768.0


def alignments(words, duration):
    return [[w["word"], [round(float(w["start"]), 3), round(float(w["end"]), 3)], "SPEAKER_MAIN"] for w in words
            if float(w["start"]) < duration and str(w.get("word", "")).strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="interruption list of the training (jsonl with path, n, script_id); one clean sample per row")
    ap.add_argument("--set", action="append", required=True, help="<name>=<run root with clean/<n>/>=<substring of the list path that marks this set>")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--path_root", default=None, help="directory the list's paths point to (default: --dst as given)")
    ap.add_argument("--duration_sec", type=float, default=60.0)
    ap.add_argument("--pre", type=float, default=1.0)
    ap.add_argument("--post", type=float, default=5.0)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sets = []
    for spec in args.set:
        name, root, key = spec.split("=", 2)
        sets.append((name, Path(root), key))
    dst = Path(args.dst)
    (dst / "data_stereo").mkdir(parents=True, exist_ok=True)
    root_out = args.path_root or str(dst)
    rows_in = [json.loads(l) for l in Path(args.list).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows, skipped, lens, qends, onsets, trimmed, n_padded = [], Counter(), [], [], [], 0, 0
    for r in rows_in:
        hit = [(nm, rt) for nm, rt, key in sets if key in r["path"]]
        if len(hit) != 1:
            skipped["set not identified"] += 1
            continue
        name, run = hit[0]
        n = str(r["n"])
        d = run / "clean" / n
        if not (d / "timeline.json").exists():
            skipped[f"{name}: no clean pass"] += 1
            continue
        tl = json.loads((d / "timeline.json").read_text(encoding="utf-8"))
        q_end, onset = tl.get("question_end"), tl.get("answer_onset")
        if q_end is None or onset is None:
            skipped[f"{name}: no question end / answer onset"] += 1
            continue
        user, moshi = read_mono(d / "input.wav"), read_mono(d / "output.wav")
        need = int(math.ceil((onset + args.post) * SR / FRAME)) * FRAME + FRAME   # the pass ends 1.2 s after Moshi's last word: a short
        L0 = int(math.ceil(max(len(user), len(moshi)) / FRAME)) * FRAME
        L = max(L0, need)                                                           # answer needs zeros appended to hold the window
        padded = need > L0
        cut = False
        if L > args.duration_sec * SR:
            L, cut = int(args.duration_sec * SR), True
            trimmed += 1
        user = np.pad(user, (0, max(0, L - len(user))))[:L]
        moshi = np.pad(moshi, (0, max(0, L - len(moshi))))[:L]
        dur = L / SR
        if onset + args.post > dur:
            skipped[f"{name}: window past the cut"] += 1
            continue
        if padded:
            n_padded += 1
        cid = f"{name}_p{int(n):03d}_clean"
        write_stereo(dst / "data_stereo" / f"{cid}.wav", moshi, user)
        js = {"alignments": alignments(tl.get("model_words") or [], dur), "event": None,
              "window": {"start": round(q_end - args.pre, 3), "end": round(onset + args.post, 3)},
              "clean": {"set": name, "script_id": tl.get("script_id") or r.get("script_id"), "n": n, "question_end_s": q_end, "answer_onset_s": onset,
                        "built_from": str(d), "padded_s": round((L - L0) / SR, 2) if padded else 0.0,
                        "target": "the clean pass's own output, unchanged (zeros appended when the pass ended before answer onset + post); no event, no tag"}}
        (dst / "data_stereo" / f"{cid}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
        rows.append({"path": f"{root_out}/data_stereo/{cid}.wav", "duration": round(dur, 3), "pair_id": f"{name}_p{int(n):03d}", "kind": "clean",
                     "script_id": js["clean"]["script_id"], "n": n, "arm": "clean", "set": name, "trimmed": int(cut)})
        lens.append(dur)
        qends.append(q_end)
        onsets.append(onset - q_end)
    with open(dst / "train_clean.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {"design": "design/dialogue_test.md section 26.1", "list": str(args.list), "samples": len(rows), "per_set": dict(Counter(r["set"] for r in rows)),
               "skipped": dict(skipped), "trimmed_at_duration": trimmed, "padded_with_zeros_to_hold_the_window": n_padded, "duration_s": {"median": round(statistics.median(lens), 2), "min": round(min(lens), 2), "max": round(max(lens), 2)} if lens else None,
               "question_end_s_median": round(statistics.median(qends), 2) if qends else None,
               "answer_latency_s": {"median": round(statistics.median(onsets), 2), "p90": round(float(np.percentile(onsets, 90)), 2)} if onsets else None,
               "window": {"pre_s": args.pre, "post_s": args.post, "note": "[question end - pre, answer onset + post]; frames outside weigh FW_OUT"},
               "hours": round(sum(lens) / 3600, 2)}
    (dst / "clean_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if args.check:
        check(dst, rows, sets)


def check(dst: Path, rows, sets):
    bad, silent_after_q = Counter(), 0
    for r in rows:
        cid = Path(r["path"]).stem
        y = read_stereo(dst / "data_stereo" / f"{cid}.wav")
        js = json.loads((dst / "data_stereo" / f"{cid}.json").read_text(encoding="utf-8"))
        run = next(rt for nm, rt, _ in sets if nm == r["set"])
        d = run / "clean" / r["n"]
        user, moshi = read_mono(d / "input.wav"), read_mono(d / "output.wav")
        L = len(y)
        q16 = lambda x: np.clip(np.round(x * 32768.0), -32768, 32767) / 32768.0  # noqa: E731
        if not np.array_equal(y[:, 0], q16(np.pad(moshi, (0, max(0, L - len(moshi))))[:L])):
            bad["left is not the clean output"] += 1
        if not np.array_equal(y[:, 1], q16(np.pad(user, (0, max(0, L - len(user))))[:L])):
            bad["right is not the clean input"] += 1
        q_end = js["clean"]["question_end_s"]
        if np.abs(y[int(q_end * SR) + FRAME:, 1]).max(initial=0.0) == 0.0:
            silent_after_q += 1
        al = js["alignments"]
        if any(al[i][1][0] > al[i + 1][1][0] for i in range(len(al) - 1)):
            bad["alignments not sorted"] += 1
        if al and al[-1][1][1] > L / SR + 0.5:
            bad["alignment past the file"] += 1
        w = js["window"]
        if not (0 <= w["start"] < w["end"] <= L / SR):
            bad["window outside the file"] += 1
        if "tag" in js or js.get("event") is not None:
            bad["tag or event present"] += 1
    print(f"check: {len(rows)} samples; user channel digitally silent from one frame after the question's end: {silent_after_q}; problems: {dict(bad) or 'none'}")
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
