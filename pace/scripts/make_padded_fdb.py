#!/usr/bin/env python3
"""Make a copy of Full-Duplex-Bench v1.5 with N seconds of silence prepended to the user channel.

Why: Moshi greets at 0.3-0.4 s and the FDB user question starts at 0.0-0.16 s, so the two overlap and
Moshi answers the question in only 7-30% of clips (see pace/README.md). With the question delayed by ~2 s
the greeting is over before the user speaks, and the overlap event lands mid-answer far more often.

For every <src>/<task>/<id>/: input.wav and clean_input.wav get `pad` seconds of digital silence in front
(same sample rate, channels and sample width); metadata.json "timestamps" and the chunk timestamps in
input.json / clean_input.json are shifted by +pad; every other file is copied unchanged.

Usage: python -I make_padded_fdb.py SRC_ROOT DST_ROOT --pad 2.0 [--tasks ...]
"""
from __future__ import annotations

import argparse
import json
import shutil
import wave
from pathlib import Path


def pad_wav(src: Path, dst: Path, pad: float) -> float:
    with wave.open(str(src), "rb") as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())
    n_pad = int(round(pad * params.framerate))
    silence = b"\x00" * (n_pad * params.nchannels * params.sampwidth)
    with wave.open(str(dst), "wb") as o:
        o.setparams(params)
        o.writeframes(silence + frames)
    return n_pad / params.framerate


def shift_json(src: Path, dst: Path, pad: float):
    d = json.loads(src.read_text())
    if "timestamps" in d:                       # metadata.json
        d["timestamps"] = [round(t + pad, 3) for t in d["timestamps"]]
    for c in d.get("chunks", []):               # input.json / clean_input.json
        c["timestamp"] = [round(t + pad, 3) if t is not None else None for t in c["timestamp"]]
    d["pad_s"] = pad
    dst.write_text(json.dumps(d, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--pad", type=float, default=2.0)
    ap.add_argument("--tasks", nargs="+", default=["talking_to_other", "background_speech",
                                                   "user_backchannel", "user_interruption"])
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    n = 0
    for task in args.tasks:
        for cdir in sorted(p for p in (src / task).iterdir() if p.is_dir()):
            out = dst / task / cdir.name
            out.mkdir(parents=True, exist_ok=True)
            for f in cdir.iterdir():
                if f.name in ("input.wav", "clean_input.wav"):
                    pad_wav(f, out / f.name, args.pad)
                elif f.name in ("metadata.json", "input.json", "clean_input.json"):
                    shift_json(f, out / f.name, args.pad)
                elif f.is_file() and not (out / f.name).exists():
                    shutil.copy2(f, out / f.name)
            n += 1
    print(f"padded {n} clips by {args.pad} s -> {dst}")


if __name__ == "__main__":
    main()
