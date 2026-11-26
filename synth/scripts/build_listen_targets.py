#!/usr/bin/env python3
"""Rearranged ("listen") targets for the step-2 training set (design/dialogue_test.md section 20.2, task pool B5): for every
script, the interruption sample and its side-talk samples get a Moshi channel that is identical frame by frame up to the
decision tag, so nothing before the tag tells the two classes apart except what the user channel carries:
  (a) the no-event audio (the side-talk sample's Moshi channel, i.e. the clean pass's answer) up to the pause point: the end of
      the word being said --pause_after s after the event begins (if Moshi is silent then, the pause point is that instant);
  (b) Moshi's own silence floor (a copy of a pause of this sample, tiled) up to the resume point;
  (c) the tag frame, event end + --tag_frame_offset frames (its audio is still silence): --token_me on the interruption sample,
      --token_other on the side-talk sample (written into the json, applied by pace/patches/moshi_finetune_tag_frames.py);
  (d) from the resume point, event end + --resume_offset frames: the interruption sample continues with its own response (its
      Moshi channel from the response's first word on), the side-talk sample with the no-event audio from the pause point on.
The user channel is untouched (the other person's reply stays where it is), the sample keeps its length (the tail is cut), the
word times move with their audio. Interruption samples whose response begins less than --min_response s after the event start
are dropped (Moshi was continuing its old sentence, not answering), and so are their script's side-talk samples. "window"
(event start - --pre s to resume + --post s) is the frame-weight window the trainer reads when present, the same for both
classes. Joins are 2 ms crossfades at frame boundaries (1920 samples); alignments shift accordingly.
Output: <dst>/data_stereo/<id>.{wav,json} (PCM16 stereo, left Moshi, right user; json: alignments, event, window, tag, listen),
<dst>/train_int.jsonl + train_st.jsonl with the new paths, <dst>/listen_summary.json. --report N prints N scripts' timelines
before / after; --check verifies every written sample (audio equalities, silence level, alignments) and, with --finetune_dir,
that the trainer's text stream has PAD at the tag frame and the resumed words where they should be.
Usage (ICE login node, moshi-ft venv, CPU; numpy only, the tokenizer check needs HF_HOME offline):
  python -I synth/scripts/build_listen_targets.py --src $W/data/synth/train_dlg_v1 --dst $W/data/synth/train_dlg_v1_listen \
      --lists $W/data/synth/train_dlg_v1/train_int.jsonl $W/data/synth/train_dlg_v1/train_st.jsonl --report 5 --check --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SR = 24000
FRAME = 1920
FPS = SR / FRAME
PAD, EPAD = 3, 0
ST_ORDER = ["st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far"]


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 2 and w.getframerate() == SR and w.getsampwidth() == 2, (path, w.getparams())
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
    return x.astype(np.float32) / 32768.0


def write_wav(path: Path, x: np.ndarray) -> None:
    y = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(y.tobytes())


def main_words(js: dict) -> list:
    return sorted([(float(a[1][0]), float(a[1][1]), a[0]) for a in js["alignments"] if a[2] == "SPEAKER_MAIN"])


def floor_segment(moshi: np.ndarray, words: list, e0: float, min_s: float = 0.5, win_s: float = 1.0) -> np.ndarray:
    """A stretch of Moshi's own non-speech audio before the event: the quietest win_s window (frame RMS) inside the gaps between
    its words of at least min_s (Moshi's trailing sounds sit at the gaps' edges, so the whole gap is not quiet); else the
    quietest window of the channel before the event."""
    n_win = int(win_s * SR)
    cands = []
    prev = 0.0
    for s, e, _ in words:
        if s > e0:
            break
        if s - prev >= min_s:
            cands.append((int(prev * SR), int(s * SR)))
        prev = max(prev, e)
    if not cands:
        cands = [(0, max(n_win, int(e0 * SR)))]
    best, best_rms = None, float("inf")
    for a, b in cands:
        for i in range(a, max(a + 1, b - n_win), FRAME):
            seg = moshi[i:i + n_win]
            if len(seg) < n_win // 2:
                continue
            r = float(np.sqrt(np.mean(seg ** 2)))
            if r < best_rms:
                best, best_rms = i, r
    if best is None:
        best = 0
    return moshi[best:best + n_win]


def tile(seg: np.ndarray, n: int, xf: int = 240) -> np.ndarray:
    """seg repeated with xf-sample crossfades (10 ms) to n samples."""
    if n <= 0:
        return np.zeros(0, np.float32)
    out = np.zeros(n, np.float32)
    pos = 0
    ramp = np.linspace(0, 1, xf, dtype=np.float32)
    while pos < n:
        piece = seg.copy()
        if pos > 0 and xf <= len(piece):
            m = min(xf, n - pos)
            out[pos:pos + m] = out[pos:pos + m] * (1 - ramp[:m]) + piece[:m] * ramp[:m]
            piece = piece[xf:]
            pos += m
        m = min(len(piece), n - pos)
        out[pos:pos + m] = piece[:m]
        pos += m
        if pos < n:
            pos -= min(xf, pos)       # overlap the next copy
    return out


def splice(a: np.ndarray, b: np.ndarray, at: int, xf: int = 48) -> np.ndarray:
    """a[:at] then b[at:] with a 2 ms crossfade around `at` (both arrays indexed on the same time axis)."""
    out = a.copy()
    out[at:] = b[at:]
    lo, hi = max(0, at - xf // 2), min(len(out), at + xf // 2)
    if hi > lo:
        r = np.linspace(0, 1, hi - lo, dtype=np.float32)
        out[lo:hi] = a[lo:hi] * (1 - r) + b[lo:hi] * r
    return out


def response_onset(words: list, e0: float, pause_s: float) -> float | None:
    """The first Moshi word after the event began that follows a pause of pause_s (the response), else None."""
    prev_end = None
    for s, e, _ in words:
        if s >= e0 and prev_end is not None and s - prev_end >= pause_s:
            return s
        if s >= e0 and prev_end is None:
            return s
        prev_end = e if prev_end is None or e > prev_end else prev_end
    return None


def pause_point(words: list, t: float) -> tuple[float, str]:
    """The end of the word being said at time t, or t itself when Moshi is silent then."""
    for s, e, _ in words:
        if s <= t < e:
            return e, "word end"
    return t, "silent"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--pause_after", type=float, default=0.4)
    ap.add_argument("--min_response", type=float, default=0.8)
    ap.add_argument("--response_pause", type=float, default=0.3, help="pause before the response's first word")
    ap.add_argument("--tag_frame_offset", type=int, default=1)
    ap.add_argument("--resume_offset", type=int, default=3)
    ap.add_argument("--token_me", type=int, default=1019)
    ap.add_argument("--token_other", type=int, default=850)
    ap.add_argument("--pre", type=float, default=1.0)
    ap.add_argument("--post", type=float, default=5.0)
    ap.add_argument("--report", type=int, default=5)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None, help="with --check: the trainer's text stream around the tag (needs the tokenizer)")
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--limit", type=int, default=0, help="first N scripts only (tests)")
    ap.add_argument("--extra_st_kinds", nargs="*", default=[], help="design 40: more event kinds rearranged like side-talk (bc bkg aside; their listen version is the rejected sample of the keep pairs)")
    args = ap.parse_args()
    for k in args.extra_st_kinds:
        if k not in ST_ORDER:
            ST_ORDER.append(k)
    src, dst = Path(args.src), Path(args.dst)
    (dst / "data_stereo").mkdir(parents=True, exist_ok=True)

    rows_by_list, rows = {}, []
    for p in args.lists:
        with open(p, encoding="utf-8") as fh:
            rs = [json.loads(l) for l in fh if l.strip()]
        rows_by_list[p] = rs
        rows += rs
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["kind"]] = r
    pairs = sorted(by_pair)
    if args.limit:
        pairs = pairs[:args.limit]
    stats = Counter()
    kept_paths = {}
    scale_db = []
    inter = None
    if args.finetune_dir:
        sys.path.insert(0, args.finetune_dir)
        from finetune.data.interleaver import Interleaver   # noqa: E402
        from moshi.models import loaders                     # noqa: E402
        spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
        inter = Interleaver(spm, FPS, PAD, EPAD, -1, keep_main_only=True, device="cpu")
    reports = []
    onsets, pauses, resumes = [], [], []

    for pid in pairs:
        kinds = by_pair[pid]
        if "int" not in kinds or not any(k in kinds for k in ST_ORDER):
            stats["script without both classes"] += 1
            continue
        r_int = kinds["int"]
        p_int = Path(r_int["path"])
        js_int = json.loads(p_int.with_suffix(".json").read_text(encoding="utf-8"))
        w_int = main_words(js_int)
        e0_i, e1_i = float(js_int["event"]["start"]), float(js_int["event"]["end"])
        r_on = response_onset(w_int, e0_i, args.response_pause)
        if r_on is None:
            stats["int dropped: no response word"] += 1
            stats["st dropped with their interruption"] += sum(k in kinds for k in ST_ORDER)
            continue
        if r_on - e0_i < args.min_response:
            stats["int dropped: response < min_response after the event start"] += 1
            stats["st dropped with their interruption"] += sum(k in kinds for k in ST_ORDER)
            continue
        src_kind = next(k for k in ST_ORDER if k in kinds)
        p_clean = Path(kinds[src_kind]["path"])
        clean = read_wav(p_clean)
        clean_m = clean[:, 0]
        js_clean = json.loads(p_clean.with_suffix(".json").read_text(encoding="utf-8"))
        w_clean = main_words(js_clean)
        # the other side-talk samples share the clean Moshi channel; count mismatches (informative)
        for k in ST_ORDER:
            if k in kinds and k != src_kind:
                other = read_wav(Path(kinds[k]["path"]))[:, 0]
                n = min(len(other), len(clean_m))
                if not np.array_equal(other[:n], clean_m[:n]):
                    stats["side-talk Moshi channels differ within a script"] += 1
        audio_int = read_wav(p_int)
        # one silence segment per script, from the clean channel, searched before the earliest event start of the script
        e0_min = min(float(json.loads(Path(kinds[k]["path"]).with_suffix(".json").read_text(encoding="utf-8"))["event"]["start"])
                     for k in kinds if k == "int" or k in ST_ORDER)
        floor = floor_segment(clean_m, w_clean, e0_min)
        # the interruption sample's channel against the clean one before the event (same audio up to the builder's peak scaling)
        n_pre = int(max(0.0, e0_i - 0.5) * SR)
        a_int, a_cl = audio_int[:n_pre, 0], clean_m[:n_pre]
        n_cmp = min(len(a_int), len(a_cl))
        r_int, r_cl = float(np.sqrt(np.mean(a_int[:n_cmp] ** 2))), float(np.sqrt(np.mean(a_cl[:n_cmp] ** 2)))
        scale_int = (r_cl / r_int) if r_int > 1e-6 and r_cl > 1e-6 else 1.0      # multiply the interruption audio by this to match the clean scale
        scale_db.append(20 * math.log10(scale_int) if scale_int > 0 else 0.0)
        rep = {"pair": pid, "samples": []}
        order = ["int"] + [k for k in ST_ORDER if k in kinds]           # the interruption first: if it is skipped, so is the script
        pair_ok = True
        for kind in order:
            r = kinds[kind]
            if not pair_ok:
                stats["st dropped with their interruption"] += 1
                continue
            p_src = Path(r["path"])
            js = json.loads(p_src.with_suffix(".json").read_text(encoding="utf-8"))
            x = audio_int if kind == "int" else read_wav(p_src)
            T = len(x)
            e0, e1 = float(js["event"]["start"]), float(js["event"]["end"])
            e1_f = int(round(e1 * FPS))
            pp, how = pause_point(w_clean, e0 + args.pause_after)
            p_f = int(math.ceil(pp * FPS))
            cut_at_end = False
            if p_f > e1_f:
                p_f, cut_at_end = e1_f, True
                stats["pause point after the event end: cut at the end"] += 1
            tag_f = e1_f + args.tag_frame_offset
            res_f = e1_f + args.resume_offset
            p_s, res_s = p_f / FPS, res_f / FPS
            n_p, n_res = p_f * FRAME, res_f * FRAME
            if n_res >= T:
                stats["resume point beyond the sample: skipped"] += 1
                if kind == "int":
                    pair_ok = False
                continue
            # (a) + (b)
            moshi = np.zeros(T, np.float32)
            n_a = min(n_p, len(clean_m), T)
            moshi[:n_a] = clean_m[:n_a]
            sil = tile(floor, T - n_a)
            moshi = splice(moshi, np.concatenate([np.zeros(n_a, np.float32), sil])[:T], n_a)
            # (d)
            if kind == "int":
                src_m = audio_int[:, 0] * scale_int
                on_f = int(math.floor(r_on * FPS))
                seg = src_m[on_f * FRAME:]
                shift = res_s - on_f / FPS
                moved = [(s + shift, e + shift, w) for s, e, w in w_int if s >= on_f / FPS]
                origin = {"response_onset_s": round(r_on, 3), "response_onset_frame": on_f}
            else:
                seg = clean_m[n_p:]
                shift = res_s - p_s
                moved = [(s + shift, e + shift, w) for s, e, w in w_clean if s >= p_s]
                origin = {}
            tail = np.zeros(T, np.float32)
            m = min(len(seg), T - n_res)
            tail[n_res:n_res + m] = seg[:m]
            if m < T - n_res:                                  # the source ran out: silence floor to the end
                tail[n_res + m:] = tile(floor, T - n_res - m)
            moshi = splice(moshi, tail, n_res)
            kept = [(s, e, w) for s, e, w in w_clean if e <= p_s + 1e-6]
            moved = [(s, e, w) for s, e, w in moved if e <= T / SR]
            new_al = [[w, [round(s, 3), round(e, 3)], "SPEAKER_MAIN"] for s, e, w in kept + moved]
            if inter is not None:   # the trainer's stream must have PAD at the tag frame (a kept word's tokens can spill over)
                stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in kept + moved], T / SR)[0, 0].tolist()
                if tag_f >= len(stream) or stream[tag_f] != PAD:
                    stats["tag frame not PAD in the trainer's stream: skipped"] += 1
                    if kind == "int":
                        pair_ok = False
                    continue
            out = np.stack([moshi, x[:, 1]], axis=1)
            cid = p_src.stem
            write_wav(dst / "data_stereo" / f"{cid}.wav", out)
            tid = args.token_me if kind == "int" else args.token_other
            new_js = {"alignments": new_al, "event": js["event"],
                      "window": {"start": round(e0 - args.pre, 3), "end": round(res_s + args.post, 3)},
                      "tag": {"frame": tag_f, "token": tid, "label": "me" if kind == "int" else "other"},
                      "listen": {"pause_point_s": round(p_s, 3), "pause_point_how": how, "cut_at_event_end": cut_at_end,
                                 "resume_s": round(res_s, 3), "event_end_frame": e1_f, "clean_source": src_kind,
                                 "first_resumed_word_s": round(moved[0][0], 3) if moved else None,
                                 "silence_floor_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(floor ** 2)) + 1e-9)), 1),
                                 "int_rescaled_db": round(20 * math.log10(scale_int), 3) if kind == "int" else None, **origin}}
            (dst / "data_stereo" / f"{cid}.json").write_text(json.dumps(new_js, ensure_ascii=False), encoding="utf-8")
            kept_paths[r["path"]] = str((dst / "data_stereo" / f"{cid}.wav").resolve())
            stats["int written" if kind == "int" else "st written"] += 1
            pauses.append(p_s - e0)
            resumes.append(res_s - e1)
            if kind == "int":
                onsets.append(r_on - e0)
            rep["samples"].append({"kind": kind, "event": [e0, e1], "pause_point": round(p_s, 2), "how": how, "tag_frame": tag_f,
                                   "tag_s": round(tag_f / FPS, 2), "resume_s": round(res_s, 2), "response_onset_orig": round(r_on, 2) if kind == "int" else None,
                                   "last_kept_word": kept[-1][2] if kept else None, "first_resumed_word": (moved[0][2], round(moved[0][0], 2)) if moved else None,
                                   "n_words_before_after": [len(w_int if kind == "int" else w_clean), len(new_al)]})
        if rep["samples"] and len(reports) < args.report:
            reports.append(rep)

    for p, rs in rows_by_list.items():
        out = dst / Path(p).name
        n = 0
        with open(out, "w", encoding="utf-8") as fh:
            for r in rs:
                if r["path"] in kept_paths:
                    r2 = dict(r)
                    r2["path"] = kept_paths[r["path"]]
                    fh.write(json.dumps(r2) + "\n")
                    n += 1
        print(f"wrote {out}: {n} of {len(rs)} rows")

    def q(v):
        v = np.asarray(v)
        return {"n": int(len(v)), "median": round(float(np.median(v)), 2), "p10": round(float(np.percentile(v, 10)), 2),
                "p90": round(float(np.percentile(v, 90)), 2)} if len(v) else {"n": 0}

    identical = identity_check(dst)
    summary = {"stats": dict(stats), "response_onset_minus_event_start_s": q(onsets), "pause_point_minus_event_start_s": q(pauses),
               "resume_minus_event_end_s": q(resumes),
               "interruption_rescale_db": {"n": len(scale_db), "median": round(float(np.median(scale_db)), 3), "p10": round(float(np.percentile(scale_db, 10)), 3),
                                           "p90": round(float(np.percentile(scale_db, 90)), 3), "max_abs": round(float(np.max(np.abs(scale_db))), 3)} if scale_db else {},
               "identical_before_tag": identical, "args": vars(args)}
    (dst / "listen_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("stats:", dict(stats))
    print("interruption audio rescaled to the clean channel's scale (dB):", summary["interruption_rescale_db"])
    print("identical before the tag (Moshi channel, interruption vs each side-talk sample of the script):", identical)
    print("response onset - event start (s):", q(onsets))
    print("pause point - event start (s):", q(pauses), "; resume - event end (s):", q(resumes))
    print("\n== timelines before / after (seconds; frames of 80 ms)")
    for rep in reports:
        print(f"-- {rep['pair']}")
        for s in rep["samples"]:
            print(f"   {s['kind']:<20} event {s['event'][0]:.2f}-{s['event'][1]:.2f} | pause point {s['pause_point']} ({s['how']}) | "
                  f"tag frame {s['tag_frame']} = {s['tag_s']} s | resume {s['resume_s']} s"
                  + (f" | response began at {s['response_onset_orig']} s before" if s['response_onset_orig'] is not None else "")
                  + f" | last kept word {s['last_kept_word']!r}, first resumed {s['first_resumed_word']} | words {s['n_words_before_after'][0]} -> {s['n_words_before_after'][1]}")

    if args.check:
        check(dst, args)


def identity_check(dst: Path) -> dict:
    """For every script: the written Moshi channel of the interruption sample and of each side-talk sample are identical (PCM16)
    from 0 to the frame before the earlier of the two tag frames, and from there to the earlier resume frame as well."""
    by = defaultdict(dict)
    for jf in (dst / "data_stereo").glob("*.json"):
        pid, kind = jf.stem.split("_", 1)
        by[pid][kind] = jf
    n_pairs = n_same = n_same_to_resume = 0
    bad = []
    for pid, kinds in by.items():
        if "int" not in kinds:
            continue
        ji = json.loads(kinds["int"].read_text(encoding="utf-8"))
        xi = read_wav(kinds["int"].with_suffix(".wav"))[:, 0]
        for kind, jf in kinds.items():
            if kind == "int":
                continue
            js = json.loads(jf.read_text(encoding="utf-8"))
            xs = read_wav(jf.with_suffix(".wav"))[:, 0]
            n_pairs += 1
            k = min(ji["tag"]["frame"], js["tag"]["frame"]) * FRAME
            r = min(int(round(ji["listen"]["resume_s"] * FPS)), int(round(js["listen"]["resume_s"] * FPS))) * FRAME
            n = min(k, len(xi), len(xs))
            same = np.array_equal(xi[:n], xs[:n])
            n_same += same
            n2 = min(r, len(xi), len(xs))
            n_same_to_resume += np.array_equal(xi[:n2], xs[:n2])
            if not same:
                d = int(np.argmax(xi[:n] != xs[:n]))
                bad.append((pid, kind, round(d / SR, 3)))
    return {"pairs_checked": n_pairs, "identical_up_to_tag": n_same, "identical_up_to_resume": n_same_to_resume, "first_differences": bad[:10]}


def check(dst: Path, args) -> None:
    """Every written sample: audio before the pause point equals the clean source (outside the crossfade), the silence stretch is
    quiet, the audio after the resume point equals its source, alignments are ordered and inside the file, no word crosses the tag
    frame; with --finetune_dir, the trainer's stream has PAD at the tag frame and EPAD / a word at or after the resume frame."""
    inter = None
    if args.finetune_dir:
        sys.path.insert(0, args.finetune_dir)
        from finetune.data.interleaver import Interleaver   # noqa: E402
        from moshi.models import loaders                     # noqa: E402
        spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
        inter = Interleaver(spm, FPS, PAD, EPAD, -1, keep_main_only=True, device="cpu")
    bad = Counter()
    n = 0
    sil_db = []
    for jf in sorted((dst / "data_stereo").glob("*.json")):
        js = json.loads(jf.read_text(encoding="utf-8"))
        x = read_wav(jf.with_suffix(".wav"))
        n += 1
        li = js["listen"]
        p_f = int(round(li["pause_point_s"] * FPS))
        res_f = int(round(li["resume_s"] * FPS))
        tag_f = js["tag"]["frame"]
        words = main_words(js)
        # silence level between the pause point and the resume point (inside, away from the joins)
        a, b = p_f * FRAME + 200, res_f * FRAME - 200
        if b - a > SR // 10:
            seg = x[a:b, 0]
            sil_db.append(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9))
            if 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) > -55:
                bad["silence stretch above -55 dBFS"] += 1
        for s, e, w in words:
            if s < 0 or e > len(x) / SR + 1e-6 or e < s:
                bad["word outside the file / negative"] += 1
            if s < tag_f / FPS < e:
                bad["word spans the tag frame"] += 1
            if li["pause_point_s"] < s < li["resume_s"]:
                bad["word inside the silence stretch"] += 1
        if words != sorted(words):
            bad["alignments not sorted"] += 1
        if inter is not None:
            stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in words], len(x) / SR)[0, 0].tolist()
            if tag_f >= len(stream) or stream[tag_f] != PAD:
                bad["tag frame not PAD in the trainer's stream"] += 1
            if res_f < len(stream) and all(t == PAD for t in stream[res_f - 1:res_f + 13]) and li.get("first_resumed_word_s") is not None:
                bad["no text token within a second after the resume frame"] += 1
            if any(t != PAD for t in stream[p_f + 1:tag_f]):
                bad["text token inside the silence stretch"] += 1
    print(f"\n== check: {n} samples; problems {dict(bad) if bad else 'none'}; silence stretch level median {np.median(sil_db):.1f} dBFS "
          f"(max {np.max(sil_db):.1f})" if sil_db else f"\n== check: {n} samples; problems {dict(bad) if bad else 'none'}")


if __name__ == "__main__":
    main()
