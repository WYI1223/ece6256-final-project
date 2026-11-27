#!/usr/bin/env python3
"""HumDial-FDBench English test (design 40.3 / 40.12): word-timed transcripts exactly as the official
Full-Duplex_Interaction/evaluation/get_transcript/infer_en.py (ASLP-lab/HumDial-FDBench f51d8eb): nvidia/parakeet-tdt-0.6b-v2
(NeMo), audio read with soundfile, channels averaged, written to a temporary wav, transcribe([tmp], timestamps=True), word
timestamps -> {"text": "...", "chunks": [{"text": w, "timestamp": [start, end]}]}. One file at a time, as the official script.

Speech Directed to Others, second step (official second_step/prepare_for_eval_first.py, pydub at millisecond resolution): with
seg = speech_segments[1] of the item's segment file (the pack's <id>.json = the official <id>_sentence.json), a = int(xmin*1000),
b = int(xmax*1000) ms: the input is cut to [a:]; the model output becomes out[:a] + silence(int((xmax - xmin)*1000) ms) + out[b:],
then cut to [a:]. Both are transcribed again ("input_crop", "output_crop"); the clean transcripts stay the first-step ones.

Instead of one json per wav (the official layout), the transcripts go into one json per subset (file quota):
  --inputs: OUT/<subset>.json = {id: {"input": T, "clean_input": T?, "input_crop": T?}} from DATA/<subset>/<id>/
  --run R:  R/asr/<subset>.json = {id: {"output": T, "clean_output": T?, "output_crop": T?}} from R/raw/<subset>/<id>/
Usage (nemo venv): python -I -B humdial_asr.py --data $W/data/humdial_fdbench/en_test [--inputs OUT_DIR] [--run RUN_DIR ...]
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SUBSETS = ["talk_to_others", "others_talk_to_user_after", "others_talk_to_user_before", "ask"]


def ms(x, sr):
    return int(x * sr / 1000)


def transcribe(model, waveform, sr):
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, waveform, sr)
        out = model.transcribe([tmp.name], timestamps=True)
    os.unlink(tmp.name)
    res = out[0]
    chunks, text = [], ""
    for w in res.timestamp["word"]:
        text += w["word"] + " "
        chunks.append({"text": w["word"], "timestamp": [w["start"], w["end"]]})
    return {"text": text.strip(), "chunks": chunks}


def crop_input(wav, sr, seg):
    a = int(float(seg["xmin"]) * 1000)
    return wav[ms(a, sr):]


def crop_output(wav, sr, seg):
    xmin, xmax = float(seg["xmin"]), float(seg["xmax"])
    a, b, sil = int(xmin * 1000), int(xmax * 1000), int((xmax - xmin) * 1000)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    y = np.concatenate([wav[:ms(a, sr)], np.zeros(ms(sil, sr), wav.dtype), wav[ms(b, sr):]])
    return y[ms(a, sr):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--run", nargs="*", default=[])
    ap.add_argument("--subsets", nargs="*", default=SUBSETS)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import nemo.collections.asr as nemo_asr
    import torch
    model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v2").to(torch.device("cuda"))
    data = Path(a.data)
    jobs = []
    if a.inputs:
        jobs.append(("inputs", None, Path(a.inputs)))
    for r in a.run:
        jobs.append(("run", Path(r), Path(r) / "asr"))
    for kind, run, out_dir in jobs:
        out_dir.mkdir(parents=True, exist_ok=True)
        for sub in a.subsets:
            meta = json.loads((data / sub / "meta.json").read_text(encoding="utf-8"))
            ids = sorted(meta)[: a.limit or None]
            dst = out_dir / f"{sub}.json"
            res = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
            t0, n = time.time(), 0
            for cid in ids:
                if cid in res:
                    continue
                r = {}
                src = (data / sub / cid) if kind == "inputs" else (run / "raw" / sub / cid)
                names = [("input", "input.wav"), ("clean_input", "clean_input.wav")] if kind == "inputs" else \
                        [("output", "output.flac"), ("clean_output", "clean_output.flac")]
                for key, fn in names:
                    if kind == "run" and not (src / fn).exists() and (src / fn.replace(".flac", ".wav")).exists():
                        fn = fn.replace(".flac", ".wav")          # runs written with --out_format wav (the smoke runs)
                    if (src / fn).exists():
                        w, sr = sf.read(src / fn)
                        r[key] = transcribe(model, w, sr)
                        n += 1
                        if sub == "talk_to_others" and key in ("input", "output"):
                            seg = meta[cid]["sentence"]["speech_segments"][1]
                            y = crop_input(w if w.ndim == 1 else w.mean(axis=1), sr, seg) if key == "input" else crop_output(w, sr, seg)
                            r[key + "_crop"] = transcribe(model, y, sr)
                            n += 1
                    elif kind == "run" and key == "output":
                        raise SystemExit(f"missing {src / fn}")
                res[cid] = r
            dst.write_text(json.dumps(res, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
            print(f"{kind} {run.name if run else ''} {sub}: {len(res)} items, {n} transcripts in {time.time() - t0:.0f} s", flush=True)
    print("HUMDIAL_ASR_DONE")


if __name__ == "__main__":
    sys.exit(main())
