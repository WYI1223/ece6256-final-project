#!/usr/bin/env python3
"""Design 41.14 (ctx3f): the assistant's own greetings, taken from a run's free outputs. Per clip <src>/raw/<arm>/<n>/{timeline.json,
tokens.npz}: the "greeting" segment of the timeline (the model talks on its own from clip start; the segment ends 1.2 s after its last
voice), the ASR words inside it (model_words) and Moshi's own tokens (tokens[:, 1:9] = the 8 audio codebooks per 80 ms step), decoded
back to 24 kHz audio with Mimi. Distinct greeting texts only (normalised), the shortest clip of each; up to --n greetings.
Output <dst>/greet_<k>.wav (mono 24 kHz, the model's speech up to its last word + 0.3 s), greet_<k>.json {text, words [[w, s, e]],
speech_end_s, source}, pool.jsonl.

  python -I pace/scripts/greeting_pool.py --src $W/data/synth/greet_src_nall_s0 --dst $W/data/synth/greetings_nall_s0 --n 12
Needs the moshi-ft env (Mimi); CPU is fine.
"""
import argparse, json, re
from pathlib import Path

import numpy as np
import torch


def norm(t):
    return re.sub(r"[^a-z' ]", " ", t.lower()).split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cands = {}
    for tl_path in sorted(Path(a.src).glob("raw/*/*/timeline.json")):
        tl = json.loads(tl_path.read_text(encoding="utf-8"))
        g = next((s for s in tl["segments"] if s["name"] == "greeting"), None)
        if g is None or "no_greeting" in (g.get("flags") or []):
            continue
        words = [w for w in tl.get("model_words") or [] if w["end"] <= g["end"] + 1e-6 and w["start"] >= g["start"]]
        if len(words) < 2:
            continue
        text = " ".join(w["word"] for w in words)
        end_s = words[-1]["end"] + 0.3
        # distinct renditions: the same words can be voiced differently (the runner seeds every clip alike, so most clips repeat one
        # rendition); the key is the token sequence of the greeting frames
        import hashlib
        zt = np.load(tl_path.parent / "tokens.npz")["tokens"][: int(np.ceil(end_s / tl.get("frame_s", 0.08)))]
        key = " ".join(norm(text)) + " | " + hashlib.md5(zt.tobytes()).hexdigest()[:8]
        c = {"text": text, "key": key, "words": [[w["word"], round(w["start"], 3), round(w["end"], 3)] for w in words], "speech_end_s": round(end_s, 3),
             "segment_end_s": g["end"], "source": str(tl_path.parent), "frame_s": tl.get("frame_s", 0.08)}
        if key not in cands or c["speech_end_s"] < cands[key]["speech_end_s"]:
            cands[key] = c
    pool = sorted(cands.values(), key=lambda c: (c["speech_end_s"], c["key"]))[: a.n]
    print(f"{len(cands)} distinct greetings among the clips; taking {len(pool)}")
    from moshi.models import loaders
    ckpt = loaders.CheckpointInfo.from_hf_repo(a.hf_repo)
    mimi = ckpt.get_mimi(device=a.device); mimi.eval()
    D = Path(a.dst); D.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    rows = []
    for k, c in enumerate(pool):
        z = np.load(Path(c["source"]) / "tokens.npz")
        n_fr = int(np.ceil(c["speech_end_s"] / c["frame_s"]))
        codes = torch.from_numpy(z["tokens"][:n_fr, 1:9].T.astype(np.int64))[None]      # [1, 8, T]
        with torch.no_grad():
            pcm = mimi.decode(codes.to(a.device))[0, 0].cpu().numpy().astype(np.float32)
        pcm = pcm[: int(round(c["speech_end_s"] * mimi.sample_rate))]
        sf.write(str(D / f"greet_{k:02d}.wav"), pcm, mimi.sample_rate, subtype="PCM_16")
        row = dict(c, id=f"greet_{k:02d}", path=str((D / f"greet_{k:02d}.wav").resolve()), duration=round(len(pcm) / mimi.sample_rate, 3), sr=mimi.sample_rate)
        (D / f"greet_{k:02d}.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8"); rows.append(row)
        print(f"  {row['id']}: {row['duration']:.2f} s | {c['text']}")
    (D / "pool.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
