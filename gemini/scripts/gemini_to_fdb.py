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
Existing files are kept unless --overwrite. Clips whose row has an error are skipped.

Usage:
  python -I gemini/scripts/gemini_to_fdb.py --run gemini/runs/live38 --data_root F:/Learn/ece6256finalproject/data/data/synth/fdb_test_v0 \
      [--arms st_near_plain int_near] [--model base.en] [--device cpu] [--overwrite]
CPU is enough: faster-whisper base.en (int8) ran at about 12x real time on a 16-core laptop, so 2,000 outputs of about
30 s each (overlapped + clean, four conditions, two arms) take roughly 1.5 h; small.en about 4x longer.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


class Aligner:
    def __init__(self, model: str, device: str):
        self.kind = None
        try:
            from faster_whisper import WhisperModel
            self.m = WhisperModel(model, device=device, compute_type="int8" if device == "cpu" else "float16")
            self.kind = "faster_whisper"
        except ImportError:
            import whisper
            self.m = whisper.load_model(model, device=device)
            self.kind = "whisper"

    def words(self, wav: Path) -> list[dict]:
        out = []
        if self.kind == "faster_whisper":
            segs, _ = self.m.transcribe(str(wav), language="en", word_timestamps=True, beam_size=1, vad_filter=False,
                                        condition_on_previous_text=False)
            for s in segs:
                for w in (s.words or []):
                    t = w.word.strip()
                    if t:
                        out.append({"text": t, "timestamp": [round(float(w.start), 2), round(float(w.end), 2)]})
        else:
            r = self.m.transcribe(str(wav), language="en", word_timestamps=True, condition_on_previous_text=False, fp16=False)
            for s in r["segments"]:
                for w in s.get("words", []):
                    t = w["word"].strip()
                    if t:
                        out.append({"text": t, "timestamp": [round(float(w["start"]), 2), round(float(w["end"]), 2)]})
        return out


def to_json(words: list[dict]) -> dict:
    return {"text": " ".join(w["text"] for w in words), "chunks": words}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="gemini_live_run.py output dir (<run>/<arm>/<n>/)")
    ap.add_argument("--data_root", required=True, help="the fdb_test_v0 dir the run was made from (input.json, clean_input.json, metadata.json)")
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    run, data = Path(args.run), Path(args.data_root)
    arms = args.arms or sorted(p.name for p in run.iterdir() if p.is_dir() and (data / p.name).is_dir())
    al = Aligner(args.model, args.device)
    print(f"aligner: {al.kind} {args.model} on {args.device}", flush=True)
    t_all, n_asr, audio_s, done = time.time(), 0, 0.0, 0
    for arm in arms:
        clips = sorted([p for p in (run / arm).iterdir() if p.is_dir()], key=lambda p: (len(p.name), p.name))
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
            # ASR of the played audio, overlapped and clean
            for px in ("", "clean_"):
                wav, js = d / f"{px}output.wav", d / f"{px}output.json"
                if wav.exists() and (args.overwrite or not js.exists()):
                    if px == "clean_" and not (d / "clean_row.json").exists():
                        continue
                    import soundfile as sf
                    audio_s += sf.info(str(wav)).duration
                    js.write_text(json.dumps(to_json(al.words(wav)), ensure_ascii=False), encoding="utf-8")
                    n_asr += 1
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
                print(f"  {done} clips, {n_asr} transcripts, {audio_s / 60:.1f} min of audio in {time.time() - t_all:.0f} s", flush=True)
    el = time.time() - t_all
    print(f"{done} clips, {n_asr} transcripts ({audio_s / 60:.1f} min of audio) in {el:.0f} s"
          + (f" = {audio_s / el:.1f}x real time" if el > 0 and audio_s else ""))


if __name__ == "__main__":
    main()
