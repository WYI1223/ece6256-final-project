#!/usr/bin/env python3
"""Whisper transcripts of the event lines as the model hears them (review round 1, the cascade baseline: the text gates of
design/dialogue_test.md sections 18–19 read the scripts' own words; a cascade would read a recogniser's). For every clip of the
laid-out set(s) that has an event line, lines/ev_<kind>.wav (the exact user-channel slice the runner plays: trimmed, scaled to the
user level) is transcribed with the same model and decode settings as pace/scripts/dialogue_asr_words.py (gemini_to_fdb.Aligner:
base.en, language en, no context carry-over; faster-whisper when installed, else openai-whisper), once whole and once cut at
--cut (0.75) of its length (what a cascade has heard when the probe's early reading of section 17 is taken).

Output csv, one row per clip: set, script_id, n, kind (the arm), text (the script's line), asr_text, asr_text_cut, dur_s, cut_s,
n_words_asr, n_words_cut, exact (asr_text equals the script's line after lower-casing and stripping punctuation).

  python -I pace/scripts/event_line_asr.py --set dlg_v1=$W/data/synth/dlg_v1/default --set dlg_v1_libri=$W/data/synth/dlg_v1_libri/default \
      --arms int st_unrelated st_related --out $W/pace/results/dialogue/event_asr/event_lines_asr.csv [--model base.en] [--device cuda] [--cut 0.75]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gemini" / "scripts"))
from gemini_to_fdb import Aligner  # noqa: E402


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return x.astype(np.float32)
    try:
        import torch
        import torchaudio.functional as taf
        return taf.resample(torch.from_numpy(x.astype(np.float32)), sr, 16000).numpy()
    except Exception:
        pass
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        return resample_poly(x.astype(np.float64), 16000 // g, sr // g).astype(np.float32)
    except Exception:
        n = int(round(len(x) * 16000 / sr))
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", s.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="<name>=<laid-out set root with <arm>/<n>/script.json>; repeatable")
    ap.add_argument("--arms", nargs="+", default=["int", "st_unrelated", "st_related"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cut", type=float, default=0.75, help="fraction of the line's length kept for the second transcript")
    args = ap.parse_args()
    t0 = time.time()
    al = Aligner(args.model, args.device, args.threads)
    print(f"aligner: {al.kind} {args.model} on {args.device} ({time.time() - t0:.1f} s to load)", flush=True)
    rows = []
    for spec in args.set:
        name, _, root = spec.partition("=")
        root = Path(root)
        for arm in args.arms:
            d_arm = root / arm
            if not d_arm.is_dir():
                print(f"no {d_arm}", file=sys.stderr)
                continue
            for d in sorted((p for p in d_arm.iterdir() if p.is_dir()), key=lambda p: int(p.name) if p.name.isdigit() else p.name):
                sj = json.loads((d / "script.json").read_text(encoding="utf-8"))
                ev = sj.get("event")
                if not ev:
                    continue
                x, sr = sf.read(d / ev["file"], dtype="float32", always_2d=True)
                a16 = to_16k(x.mean(axis=1), sr)
                words = al._words_16k(a16)
                cut = a16[: int(len(a16) * args.cut)]
                words_cut = al._words_16k(cut) if len(cut) > 1600 else []
                asr = " ".join(w for w, _, _ in words)
                asr_cut = " ".join(w for w, _, _ in words_cut)
                rows.append({"set": name, "script_id": sj.get("script_id"), "n": d.name, "kind": ev.get("kind", arm), "text": ev["text"],
                             "asr_text": asr, "asr_text_cut": asr_cut, "dur_s": round(len(a16) / 16000, 3), "cut_s": round(len(cut) / 16000, 3),
                             "n_words_asr": len(words), "n_words_cut": len(words_cut), "exact": int(norm(asr) == norm(ev["text"]))})
            print(f"{name}/{arm}: {sum(1 for r in rows if r['set'] == name and r['kind'] == (arm))} lines ({time.time() - t0:.0f} s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for name in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == name]
        wer_proxy = sum(1 for r in rs if r["exact"]) / len(rs)
        print(f"{name}: {len(rs)} lines; exact after normalisation {100 * wer_proxy:.0f}%; words asr / script median "
              f"{np.median([r['n_words_asr'] for r in rs]):.0f} / {np.median([len(r['text'].split()) for r in rs]):.0f}; cut words median {np.median([r['n_words_cut'] for r in rs]):.0f}")
    print(f"wrote {out} ({len(rows)} rows) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
