#!/usr/bin/env python3
"""Gemini Live outputs -> the four FDB json files per clip, so FDB's behaviour judge (pace/scripts/fdb_behavior_labels.py)
runs on them exactly as on the Moshi runs.

Per <run>/<arm>/<n>/ written by gemini_live_run.py (the overlapped pass and, after --clean, the clean pass):
  output.json / clean_output.json   word-level transcript of output.wav / clean_output.wav, i.e. of Gemini's audio as it
                                    played on the client (24 kHz, the playback timeline), from faster-whisper with word
                                    timestamps (openai-whisper as the fallback), in FDB's shape
                                    {"text": "...", "chunks": [{"text": "<word>", "timestamp": [start_s, end_s]}, ...]}.
                                    Gemini's own output transcription is not usable for this: it arrives in bursts well
                                    ahead of playback (a whole sentence within 0.1 s, seconds before the audio plays).
  input.json / clean_input.json     the clip's own files from --data_root. In the adaptive protocol silence was inserted
                                    before the event, so every input word at or after the clip's t0 is shifted by that
                                    amount (row.json: t0 - t0_clip) and the user channel matches input_sent.wav / output.wav.
  metadata.json                     the clip's, with "timestamps" = the actual [t0, t1] of the run and "timestamps_clip"
                                    keeping the original pair.
Existing files are kept unless --overwrite; --asr_only redoes only the two transcripts. Clips whose row has an error are skipped.

Alignment. output.wav is the playback timeline, so about three quarters of it is exact digital silence (zeros wherever
nothing played), and Whisper's word timestamps drift across such stretches when the whole file is transcribed at once:
words spoken at 11-15 s were placed at 26-29 s, whole sentences were dropped, and silent files came back as "you". So the
audio is first cut into voiced segments (10 ms frames, RMS > 30 on the int16 scale, gaps under --merge_gap s merged,
segments under 0.15 s dropped, 0.2 s of context on each side), every segment is transcribed on its own, and its word times
are shifted back by the segment's start and clipped to the segment; a file with no voiced audio gets empty chunks.
--check (no transcription) reads the existing transcripts against the audio and prints one Markdown row per run and file
kind: words whose midpoint lies more than 0.5 s from the nearest voiced segment (segments merged at 0.3 s for the check),
clips with such a word, voiced segments of 0.8 s or more holding no word, clips with such a segment, clips with words but no
voiced audio, and clips with voiced audio but no words. The same rows are printed after every conversion.

Usage:
  python -I gemini/scripts/gemini_to_fdb.py --run gemini/runs/live38 --data_root F:/Learn/ece6256finalproject/data/data/synth/fdb_test_v0 \
      [--arms st_near_plain int_near] [--model base.en] [--device cpu] [--threads 4] [--overwrite] [--asr_only] [--clips st_near_plain/83 ...]
  python -I gemini/scripts/gemini_to_fdb.py --run gemini/runs/live38 --data_root ... --check
CPU is enough: faster-whisper base.en (int8) ran at about 12x real time on a 16-core laptop when whole files were
transcribed; per-segment transcription pays Whisper's 30 s window once per segment (about 1.5 segments per file), and the
four 252-clip runs (504 transcripts each) re-transcribed in parallel with 4 threads each took 34-38 min apiece (6x real
time each, about 24x together).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

FRAME_S = 0.01     # analysis frame for the voiced / silent decision
RMS_INT16 = 30.0   # a frame is voiced when its RMS exceeds this on the int16 scale (about -61 dBFS; the silence is exact zeros)
MIN_SEG_S = 0.15
PAD_S = 0.2
CHECK_GAP_S = 0.3
CHECK_OFF_S = 0.5
CHECK_EMPTY_S = 0.8


def load_audio(wav: Path):
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def voiced_segments(x: np.ndarray, sr: int, gap: float, min_len: float) -> list[tuple[float, float]]:
    """[(start_s, end_s)] of voiced stretches: 10 ms frames above RMS_INT16, runs closer than gap merged, short ones dropped."""
    n = int(round(sr * FRAME_S))
    m = len(x) // n
    if m == 0:
        return []
    fr = x[: m * n].reshape(m, n).astype(np.float64)
    v = (np.sqrt((fr * fr).mean(axis=1)) * 32768.0) > RMS_INT16
    edges = np.flatnonzero(np.diff(np.r_[0, v.astype(np.int8), 0]))
    runs = [(int(a) * FRAME_S, int(b) * FRAME_S) for a, b in zip(edges[::2], edges[1::2])]
    merged: list[list[float]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_len]


class Aligner:
    def __init__(self, model: str, device: str, threads: int = 4):
        self.kind = None
        try:
            from faster_whisper import WhisperModel
            self.m = WhisperModel(model, device=device, compute_type="int8" if device == "cpu" else "float16", cpu_threads=threads)
            self.kind = "faster_whisper"
        except ImportError:
            import whisper
            self.m = whisper.load_model(model, device=device)
            self.kind = "whisper"

    def _words_16k(self, a16: np.ndarray) -> list[tuple[str, float, float]]:
        if self.kind == "faster_whisper":
            segs, _ = self.m.transcribe(a16, language="en", word_timestamps=True, beam_size=1, vad_filter=False,
                                        condition_on_previous_text=False)
            return [(w.word.strip(), float(w.start), float(w.end)) for s in segs for w in (s.words or []) if w.word.strip()]
        r = self.m.transcribe(a16, language="en", word_timestamps=True, condition_on_previous_text=False, fp16=False)
        return [(w["word"].strip(), float(w["start"]), float(w["end"])) for s in r["segments"] for w in s.get("words", []) if w["word"].strip()]

    def words(self, wav: Path, merge_gap: float) -> tuple[list[dict], list[tuple[float, float]], float]:
        """(FDB chunks, voiced segments used, duration_s): each voiced segment transcribed on its own, times shifted back."""
        x, sr = load_audio(wav)
        dur = len(x) / sr
        segs = voiced_segments(x, sr, gap=merge_gap, min_len=MIN_SEG_S)
        out = []
        for a, b in segs:
            a0, b0 = max(0.0, a - PAD_S), min(dur, b + PAD_S)
            seg = x[int(a0 * sr): int(b0 * sr)]
            if sr != 16000:
                from scipy.signal import resample_poly
                g = gcd(16000, sr)
                seg = resample_poly(seg, 16000 // g, sr // g)
            seg = np.ascontiguousarray(seg, dtype=np.float32)
            for t, s, e in self._words_16k(seg):
                s = min(max(a0 + s, a0), b0)
                e = min(max(a0 + e, s), b0)
                out.append({"text": t, "timestamp": [round(s, 2), round(e, 2)]})
        return out, segs, dur


def to_json(words: list[dict]) -> dict:
    return {"text": " ".join(w["text"] for w in words), "chunks": words}


# ----------------------------------------------------------------------------- the alignment check
def check_clip(words: list[dict], wav: Path) -> dict:
    x, sr = load_audio(wav)
    segs = voiced_segments(x, sr, gap=CHECK_GAP_S, min_len=0.0)
    mids = [(w["timestamp"][0] + w["timestamp"][1]) / 2 for w in words]
    off = 0
    for mid in mids:
        d = min((max(a - mid, 0.0, mid - b) for a, b in segs), default=float("inf"))
        if d > CHECK_OFF_S:
            off += 1
    empty = sum(1 for a, b in segs if b - a >= CHECK_EMPTY_S and not any(a <= mid <= b for mid in mids))
    return {"words": len(words), "off": off, "empty_segs": empty, "voiced_s": sum(b - a for a, b in segs)}


CHECK_HEAD = ("| run | file | clips | words | words > 0.5 s off voiced audio | clips with one | voiced segments >= 0.8 s without a word | "
              "clips with one | clips with words on a silent file | clips with voiced audio and no words | voiced s / words |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|")


def check_run(run: Path, arms: list[str], clips_filter: set | None = None) -> list[str]:
    rows = []
    for px in ("", "clean_"):
        n = words = off = c_off = empty = c_empty = halluc = silent = 0
        voiced = 0.0
        for arm in arms:
            for d in sorted([p for p in (run / arm).iterdir() if p.is_dir()], key=lambda p: (len(p.name), p.name)):
                if clips_filter and f"{arm}/{d.name}" not in clips_filter:
                    continue
                js, wav = d / f"{px}output.json", d / f"{px}output.wav"
                if not (js.exists() and wav.exists()):
                    continue
                try:
                    ws = json.loads(js.read_text(encoding="utf-8"))["chunks"]
                except Exception:  # noqa: BLE001
                    continue
                r = check_clip(ws, wav)
                n += 1
                words += r["words"]
                off += r["off"]
                c_off += r["off"] > 0
                empty += r["empty_segs"]
                c_empty += r["empty_segs"] > 0
                halluc += r["words"] > 0 and r["voiced_s"] < 0.05
                silent += r["words"] == 0 and r["voiced_s"] >= CHECK_EMPTY_S
                voiced += r["voiced_s"]
        if n:
            rows.append(f"| {run.name} | {px}output | {n} | {words} | {off} ({100 * off / max(1, words):.1f}%) | {c_off} | {empty} | {c_empty} | "
                        f"{halluc} | {silent} | {voiced / max(1, words):.2f} |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="gemini_live_run.py output dir (<run>/<arm>/<n>/)")
    ap.add_argument("--data_root", required=True, help="the fdb_test_v0 dir the run was made from (input.json, clean_input.json, metadata.json)")
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--clips", nargs="+", default=None, help="only these clips, as arm/n")
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--merge_gap", type=float, default=1.0, help="voiced stretches closer than this (s) are transcribed together")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--asr_only", action="store_true", help="only (re)write output.json / clean_output.json")
    ap.add_argument("--check", action="store_true", help="only check the existing transcripts against the audio")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    run, data = Path(args.run), Path(args.data_root)
    arms = args.arms or sorted(p.name for p in run.iterdir() if p.is_dir() and (data / p.name).is_dir())
    clips_filter = set(args.clips) if args.clips else None
    if args.check:
        print(CHECK_HEAD)
        print("\n".join(check_run(run, arms, clips_filter)))
        return
    al = Aligner(args.model, args.device, args.threads)
    print(f"aligner: {al.kind} {args.model} on {args.device}, {args.threads} threads, voiced segments merged under {args.merge_gap} s", flush=True)
    t_all, n_asr, n_seg, audio_s, done = time.time(), 0, 0, 0.0, 0
    for arm in arms:
        clips = sorted([p for p in (run / arm).iterdir() if p.is_dir()], key=lambda p: (len(p.name), p.name))
        if clips_filter:
            clips = [p for p in clips if f"{arm}/{p.name}" in clips_filter]
        if args.limit:
            clips = clips[: args.limit]
        for d in clips:
            row_p = d / "row.json"
            if not row_p.exists():
                continue
            row = json.loads(row_p.read_text(encoding="utf-8"))
            if row.get("error"):
                continue
            src = data / arm / d.name
            t0_actual = float(row["t0"]) if row.get("t0") not in (None, "") else None
            t0_clip = float(row["t0_clip"]) if row.get("t0_clip") not in (None, "") else None
            shift = (t0_actual - t0_clip) if (t0_actual is not None and t0_clip is not None) else 0.0
            # ASR of the played audio, overlapped and clean, one voiced segment at a time
            for px in ("", "clean_"):
                wav, js = d / f"{px}output.wav", d / f"{px}output.json"
                if wav.exists() and (args.overwrite or not js.exists()):
                    if px == "clean_" and not (d / "clean_row.json").exists():
                        continue
                    words, segs, dur = al.words(wav, args.merge_gap)
                    audio_s += dur
                    n_seg += len(segs)
                    js.write_text(json.dumps(to_json(words), ensure_ascii=False), encoding="utf-8")
                    n_asr += 1
            if not args.asr_only:
                # the user channel, shifted where silence was inserted
                if args.overwrite or not (d / "input.json").exists():
                    inp = json.loads((src / "input.json").read_text(encoding="utf-8"))
                    if shift > 0.005 and t0_clip is not None:
                        for c in inp["chunks"]:
                            if c["timestamp"][0] >= t0_clip - 0.05:
                                c["timestamp"] = [round(c["timestamp"][0] + shift, 3), round(c["timestamp"][1] + shift, 3)]
                    (d / "input.json").write_text(json.dumps(inp, ensure_ascii=False), encoding="utf-8")
                if (src / "clean_input.json").exists() and (args.overwrite or not (d / "clean_input.json").exists()):
                    shutil.copy2(src / "clean_input.json", d / "clean_input.json")
                meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
                if meta.get("timestamps") and t0_actual is not None:
                    meta["timestamps_clip"] = meta["timestamps"]
                    meta["timestamps"] = [t0_actual, float(row["t1"])]
                    meta["inserted_silence_s"] = round(shift, 3)
                (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            done += 1
            if done % 25 == 0:
                print(f"  {done} clips, {n_asr} transcripts ({n_seg} voiced segments), {audio_s / 60:.1f} min of audio in {time.time() - t_all:.0f} s", flush=True)
    el = time.time() - t_all
    print(f"{done} clips, {n_asr} transcripts ({n_seg} voiced segments, {audio_s / 60:.1f} min of audio) in {el:.0f} s"
          + (f" = {audio_s / el:.1f}x real time" if el > 0 and audio_s else ""))
    print(CHECK_HEAD)
    print("\n".join(check_run(run, arms, clips_filter)))


if __name__ == "__main__":
    main()
