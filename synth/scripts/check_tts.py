#!/usr/bin/env python3
"""Quality check for the rendered event lines: intelligibility (Whisper WER) and voice match (ECAPA cosine).

For every render in a tts_events.py manifest:
  * WER of Whisper (--whisper_model, default base.en) against the intended text, after lower-casing and
    stripping punctuation;
  * ECAPA cosine (speechbrain/spkrec-ecapa-voxceleb, the G0 gate's model) to the same-voice reference
    (the user-role speaker's clean speech, refs/<dialogue>_spk<b>.wav) and to the reference it was actually
    rendered from (equal for voice=same; for voice=other this is the other speaker).
Writes <out>.csv (one row per render) and prints a summary per voice: median WER, share with WER > 0.5,
median cosine to the user's voice. A render whose line the gate would call "not the user" has a low cosine.

Env: moshi-ft (openai-whisper, speechbrain, torchaudio). GPU recommended (whisper on CPU is slow on the
login nodes): run it inside a GPU job or with LIMIT in a smoke job.
Usage: python -I check_tts.py --manifest DATA/synth/tts_v0/manifest.jsonl --out DATA/synth/tts_v0/check \
           --ecapa_savedir $W/runs/g0/ecapa [--whisper_model base.en] [--limit 30]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF


def norm(s: str):
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split()


def wer(ref, hyp) -> float:
    r, h = norm(ref), norm(hyp)
    if not r:
        return 0.0
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return float(d[len(r), len(h)] / len(r))


def load16k(path) -> torch.Tensor:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    t = torch.from_numpy(x.mean(1))
    if sr != 16000:
        t = AF.resample(t, sr, 16000)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.csv and <out>.json)")
    ap.add_argument("--ecapa_savedir", required=True)
    ap.add_argument("--ecapa_source", default="speechbrain/spkrec-ecapa-voxceleb")
    ap.add_argument("--whisper_model", default="base.en")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    refs_dir = Path(args.manifest).parent / "refs"

    import whisper
    from speechbrain.inference.speaker import EncoderClassifier
    wm = whisper.load_model(args.whisper_model, device=args.device)
    ecapa = EncoderClassifier.from_hparams(source=args.ecapa_source, savedir=args.ecapa_savedir,
                                           run_opts={"device": args.device})

    emb_cache = {}

    def emb(path):
        if path not in emb_cache:
            with torch.no_grad():
                e = ecapa.encode_batch(load16k(path)[None].to(args.device)).squeeze()
            emb_cache[path] = torch.nn.functional.normalize(e, dim=0).cpu()
        return emb_cache[path]

    # same-voice reference per event = the user-role speaker's reference used by voice=same renders
    def ref_path(r):  # refs are <split>_<dialogue>_spk<n>.wav; manifests written before 2026-11-09 have no ref_split
        pre = f"{r['ref_split']}_" if r.get("ref_split") else ""
        return refs_dir / f"{pre}{r['ref_dialogue']}_spk{r['ref_spk']}.wav"

    user_ref = {r["event_id"]: ref_path(r) for r in rows if r["voice"] == "same"}
    out_rows = []
    for i, r in enumerate(rows):
        # pass the samples, not the path: whisper's own loader shells out to ffmpeg, which the nodes lack
        audio = load16k(r["path"]).numpy()
        res = wm.transcribe(audio, language="en", fp16=args.device.startswith("cuda"))
        hyp = res["text"]
        own_ref = ref_path(r)
        e = emb(r["path"])
        cos_own = float((e * emb(own_ref)).sum())
        uref = user_ref.get(r["event_id"])
        cos_user = float((e * emb(uref)).sum()) if uref and uref.exists() else float("nan")
        out_rows.append({"event_id": r["event_id"], "key": r["key"], "voice": r["voice"], "dur": r["dur"],
                         "text": r["text"], "asr": hyp.strip(), "wer": round(wer(r["text"], hyp), 3),
                         "cos_own_ref": round(cos_own, 3), "cos_user_ref": round(cos_user, 3)})
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    summ = {}
    for voice in sorted({r["voice"] for r in out_rows}):
        rs = [r for r in out_rows if r["voice"] == voice]
        cu = [r["cos_user_ref"] for r in rs if r["cos_user_ref"] == r["cos_user_ref"]]
        summ[voice] = {"n": len(rs), "wer_median": round(statistics.median(r["wer"] for r in rs), 3),
                       "wer_gt_0.5": round(sum(r["wer"] > 0.5 for r in rs) / len(rs), 3),
                       "cos_own_ref_median": round(statistics.median(r["cos_own_ref"] for r in rs), 3),
                       "cos_user_ref_median": round(statistics.median(cu), 3) if cu else None,
                       "dur_median": round(statistics.median(r["dur"] for r in rs), 2)}
    Path(str(out) + ".json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    worst = sorted(out_rows, key=lambda r: -r["wer"])[:5]
    for r in worst:
        print(f"  WER {r['wer']:.2f} [{r['voice']}] {r['text']!r} -> {r['asr']!r}")
    print("CHECK_TTS_DONE")


if __name__ == "__main__":
    main()
