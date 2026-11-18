#!/usr/bin/env python3
"""ASR words for the dialogue test: transcribe output.wav of every clip under <run_root>/<arm>/<n>/ with the same aligner the
Gemini side uses (gemini/scripts/gemini_to_fdb.py: the audio is cut into voiced stretches, each transcribed on its own with
word timestamps; faster-whisper when installed, else openai-whisper) and write them into timeline.json as `model_words_asr`
(the text-stream words stay in `model_words`). The judge reads the ASR words of both systems, one source for both, and it
side-steps Moshi's text stream dropping letters after apostrophes. Also writes output_asr.json (FDB chunks) next to it.

  python -I pace/scripts/dialogue_asr_words.py --run_root RUN/raw [--arms st_unrelated st_related int clean] \
      [--model base.en] [--device cuda|cpu] [--threads 4] [--merge_gap 1.0] [--overwrite]
ICE: the moshi-ft venv (openai-whisper, base.en cached under ~/.cache/whisper); laptop: venv-gemini (faster-whisper).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gemini" / "scripts"))
from gemini_to_fdb import Aligner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--arms", nargs="+", default=["st_unrelated", "st_related", "int", "clean"])
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--merge_gap", type=float, default=1.0, help="voiced stretches closer than this (s) are transcribed together")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    R = Path(args.run_root)
    clips = []
    for arm in args.arms:
        d_arm = R / arm
        if not d_arm.is_dir():
            continue
        ds = sorted([p for p in d_arm.iterdir() if p.is_dir() and (p / "output.wav").exists() and (p / "timeline.json").exists()],
                    key=lambda p: int(p.name) if p.name.isdigit() else p.name)
        clips += ds[: args.limit] if args.limit else ds
    todo = [d for d in clips if args.overwrite or "model_words_asr" not in json.loads((d / "timeline.json").read_text(encoding="utf-8"))]
    print(f"{len(clips)} clips, {len(todo)} to transcribe", flush=True)
    if not todo:
        return
    t0 = time.time()
    al = Aligner(args.model, args.device, args.threads)
    print(f"aligner: {al.kind} {args.model} on {args.device} ({time.time() - t0:.1f} s to load)", flush=True)
    n = 0
    for d in todo:
        t1 = time.time()
        chunks, segs, dur = al.words(d / "output.wav", args.merge_gap)
        tl = json.loads((d / "timeline.json").read_text(encoding="utf-8"))
        tl["model_words_asr"] = [{"word": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]} for c in chunks]
        tl["model_words_asr_source"] = (f"{al.kind} {args.model} on output.wav, each voiced stretch on its own (merge gap {args.merge_gap} s); "
                                        "times on output.wav's clock")
        (d / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "output_asr.json").write_text(json.dumps({"text": " ".join(c["text"] for c in chunks), "chunks": chunks}, ensure_ascii=False),
                                           encoding="utf-8")
        n += 1
        print(f"  [{d.parent.name}/{d.name}] {dur:.1f} s, {len(segs)} stretches, {len(chunks)} words in {time.time() - t1:.1f} s", flush=True)
    print(f"model_words_asr written for {n} clips in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
