#!/usr/bin/env python3
"""Moshi says a written "I can't ..." sentence in the context of a side-talk training sample (design/dialogue_test.md section 32.1).

For every selected sample (a no-reply side-talk sample of the rearranged "listen" sets, st_unrelated / st_related) the model is run
on the sample's own prefix with both of its streams forced to the training target up to the tag frame (as pace/scripts/rollout_sample.py:
TokenForcer of pilot_R/scripts/run_moshi_offline.py, the text stream from the trainer's Interleaver, the audio codes from Mimi
frame by frame). From the tag frame on only what the target of section 32 needs is forced:
  tag frame            text = the "other" tag token; audio = the sample's own floor (Mimi codes of its quietest pre-event second, tiled)
  next --floor_frames  text = PAD; audio = the floor                      (the 2 s wait)
  then                 text = EPAD, the sentence's pieces one every --pace frames with PAD between; audio FREE (sampled): the model
                       voices the forced text itself; after the last piece --free_tail_frames more free frames (the last word ends),
                       then the floor is forced again for the rest of --tail_frames (the model would otherwise keep talking)
The decoded free audio from the sentence's first frame is kept as the sentence's recording; Whisper (gemini/scripts/gemini_to_fdb.Aligner,
the aligner the dialogue judge uses) transcribes it with word times, and the word error rate against the written sentence decides
whether the recording is usable (--wer_max), and when the sentence has a negation (can't, don't, not ...) the transcript must
keep one (a dropped "n't" would flip the meaning). The sentences come from --table (synth/events/decline_v1.jsonl, keyed by script_id and
kind). Selection: --n samples, stratified over (set, kind) in proportion, seed --seed.

Outputs under --out: <id>.wav (mono 24 kHz, the sentence region: floor end -> tail end), <id>.npz (text_tokens of the free region,
pcm float16), <id>.json (sample path, tag / cut frames, the piece layout, the ASR words with times relative to the region's start,
wer, ok), decline_gen.jsonl (one line per sample) and summary.json. synth/scripts/build_decline_targets.py assembles the training
targets from these.

  python -I pace/scripts/decline_generate.py --list $W/configs/v2_nall_st.jsonl --table $W/synth/events/decline_v1.jsonl --n 300 \\
      --out $W/runs/decline_gen_v1 --lora_weight <ckpt>/consolidated/lora.safetensors --config_path <ckpt>/consolidated/config.json \\
      --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "pilot_R" / "scripts"))
sys.path.insert(0, str(HERE.parent.parent / "synth" / "scripts"))
sys.path.insert(0, str(HERE.parent.parent / "gemini" / "scripts"))
from run_moshi_offline import TokenForcer, seed_all  # noqa: E402
from build_listen_targets import FPS, FRAME, PAD, SR, floor_segment, main_words, read_wav, tile  # noqa: E402

EPAD = 0
WORD_MARK = "▁"
KINDS = ("st_unrelated", "st_related")


def set_of(path: str) -> str:
    return Path(path).parent.parent.name.replace("train_dlg_", "").replace("_listen", "")


def text_stream(inter, js: dict, n_frames: int) -> list:
    words = [(w[0], (float(w[1][0]), float(w[1][1])), "SPEAKER_MAIN") for w in js["alignments"]]
    s = inter.prepare_item(words, n_frames / FPS)[0, 0].tolist()
    return (s + [PAD] * n_frames)[:n_frames]


def norm_words(text: str) -> list:
    return [w for w in re.sub(r"[^a-z' ]", " ", text.lower().replace("’", "'")).split() if w]


def wer(ref: list, hyp: list) -> float:
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(hyp)] / max(1, len(ref))


def write_mono(path: Path, x: np.ndarray) -> None:
    y = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(y.tobytes())


def select(rows: list, table: dict, kinds, n: int, seed: int) -> list:
    rows = [r for r in rows if r["kind"] in kinds and (r["script_id"], r["kind"]) in table]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(set_of(r["path"]), r["kind"])].append(r)
    rng = random.Random(seed)
    total = sum(len(g) for g in groups.values())
    out = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: r["path"])
        k = min(len(g), int(round(n * len(g) / total))) if n else len(g)
        out += rng.sample(g, k)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, help="side-talk sample list (jsonl with path, kind, script_id)")
    ap.add_argument("--table", required=True, help="sentences: jsonl with script_id, kind, decline (a _meta line is skipped)")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS))
    ap.add_argument("--n", type=int, default=300, help="samples to take, stratified over (set, kind); 0 = all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--lora_weight", default=None)
    ap.add_argument("--config_path", default=None)
    ap.add_argument("--finetune_dir", required=True)
    ap.add_argument("--tag_other", type=int, default=850)
    ap.add_argument("--floor_frames", type=int, default=25, help="forced quiet frames after the tag frame (2 s)")
    ap.add_argument("--pace", type=int, default=2, help="frames per text piece (2 = about 6 pieces / s)")
    ap.add_argument("--tail_frames", type=int, default=12, help="PAD frames after the last piece")
    ap.add_argument("--free_tail_frames", type=int, default=4, help="of the tail frames, the first ones with free audio (the last word ends); the rest force the floor")
    ap.add_argument("--asr_model", default="base.en")
    ap.add_argument("--wer_max", type=float, default=0.3)
    ap.add_argument("--sample_seed", type=int, default=4242)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if (args.lora_weight is None) != (args.config_path is None):
        raise SystemExit("--lora_weight and --config_path go together")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for l in Path(args.table).read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if "decline" in r and "script_id" in r:
            table[(r["script_id"], r["kind"])] = r["decline"]
    rows = [json.loads(l) for l in Path(args.list).read_text(encoding="utf-8").splitlines() if l.strip()]
    sel = select(rows, table, args.kinds, args.n, args.seed)
    if args.limit:
        sel = sel[: args.limit]
    print(f"{len(sel)} samples selected from {len(rows)} rows ({len(table)} sentences): "
          + ", ".join(f"{k[0]} {k[1]} {v}" for k, v in sorted(collections.Counter((set_of(r['path']), r['kind']) for r in sel).items())), flush=True)

    sys.path.insert(0, args.finetune_dir)
    from finetune.data.interleaver import Interleaver  # noqa: E402
    from moshi.models import LMGen, loaders  # noqa: E402

    t0 = time.time()
    ckpt = loaders.CheckpointInfo.from_hf_repo(args.hf_repo, config_path=args.config_path, lora_weights=args.lora_weight)
    mimi = ckpt.get_mimi(device=args.device)
    tok = ckpt.get_text_tokenizer()
    lm = ckpt.get_moshi(device=args.device, dtype=torch.bfloat16, fuse_lora=args.lora_weight is not None)
    inter = Interleaver(tok, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
    forcer = TokenForcer(lm)
    lm_gen = LMGen(lm, on_text_hook=forcer.text_hook, on_audio_hook=forcer.audio_hook, **ckpt.lm_gen_config)
    assert mimi.frame_size == FRAME and mimi.sample_rate == SR
    max_delay, dep_q = forcer.max_delay, lm.dep_q
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    with torch.no_grad():
        for _ in range(4):
            codes = mimi.encode(torch.zeros(1, 1, FRAME, device=args.device))
            for c in range(codes.shape[-1]):
                tk = lm_gen.step(codes[:, :, c:c + 1])
                if tk is not None:
                    mimi.decode(tk[:, 1:])
    torch.cuda.synchronize()
    print(f"[load] {time.time() - t0:.0f} s; delays {forcer.delays} (max {max_delay}), dep_q {dep_q}", flush=True)

    def enc_frames(x: np.ndarray) -> np.ndarray:
        """Mimi codes [8, n] of n whole frames of mono audio, frame by frame in streaming mode."""
        n = len(x) // FRAME
        mimi.reset_streaming()
        cs = [mimi.encode(torch.from_numpy(np.ascontiguousarray(x[t * FRAME: (t + 1) * FRAME])).to(args.device)[None, None])[0].cpu().numpy() for t in range(n)]
        mimi.reset_streaming()
        return np.concatenate(cs, axis=1)

    log = open(out / "decline_gen.jsonl", "a", encoding="utf-8")
    done = 0
    for r in sel:
        p = Path(r["path"])
        sid = f"{set_of(r['path'])}_{p.stem}"
        if (out / f"{sid}.npz").exists() and not args.overwrite:
            continue
        sentence = table[(r["script_id"], r["kind"])]
        x = read_wav(p)
        js = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        n_frames = len(x) // FRAME
        cut = int(js["tag"]["frame"])
        pieces = tok.encode(sentence)
        s0 = cut + 1 + args.floor_frames                       # EPAD frame; pieces from s0 + 1
        piece_frames = [s0 + 1 + i * args.pace for i in range(len(pieces))]
        total = piece_frames[-1] + 1 + args.tail_frames          # content frames fed
        user = np.zeros((total + max_delay) * FRAME, np.float32)
        m = min(len(user), len(x))
        user[:m] = x[:m, 1]
        ts = time.time()
        with torch.no_grad():
            text = text_stream(inter, js, n_frames)
            moshi_codes = enc_frames(x[: cut * FRAME, 0])
            floor = tile(floor_segment(x[:, 0], main_words(js), cut / FPS), (args.floor_frames + 1 + args.tail_frames) * FRAME)
            floor_codes = enc_frames(floor)
            forcer.rows = {}
            for t in range(cut):
                row = np.full(1 + dep_q, -1, np.int64)
                row[0] = text[t]
                row[1: 1 + dep_q] = moshi_codes[: dep_q, t]
                forcer.rows[t + max_delay] = row
            for i in range(args.floor_frames + 1):               # tag frame + the wait: text tag / PAD, audio = the floor
                row = np.full(1 + dep_q, -1, np.int64)
                row[0] = args.tag_other if i == 0 else PAD
                row[1: 1 + dep_q] = floor_codes[: dep_q, i]
                forcer.rows[cut + i + max_delay] = row
            layout = {s0: EPAD}
            for f, pc in zip(piece_frames, pieces):
                layout[f] = pc
            t_floor = piece_frames[-1] + 1 + args.free_tail_frames   # from here the floor is forced again
            for t in range(s0, total):                           # the sentence: text forced, audio free until t_floor
                row = np.full(1 + dep_q, -1, np.int64)
                row[0] = layout.get(t, PAD)
                if t >= t_floor:
                    row[1: 1 + dep_q] = floor_codes[: dep_q, args.floor_frames + 1 + (t - t_floor)]
                forcer.rows[t + max_delay] = row
            forcer.n_forced = forcer.missing = 0
            forcer.active = True
            lm_gen.reset_streaming()
            mimi.reset_streaming()
            seed_all(args.sample_seed)
            skip = 1
            toks, pcm = [], []
            for i in range(total + max_delay):
                codes = mimi.encode(torch.from_numpy(user[i * FRAME: (i + 1) * FRAME]).to(args.device)[None, None])
                if skip:
                    mimi.reset_streaming()
                    skip -= 1
                forcer.frame = i
                for c in range(codes.shape[-1]):
                    tk = lm_gen.step(codes[:, :, c:c + 1])
                    if tk is not None:
                        content = i - max_delay
                        if content >= s0:
                            toks.append(int(tk[0, 0, 0].item()))
                            pcm.append(mimi.decode(tk[:, 1:]).float().cpu().numpy()[0, 0])
                        else:
                            mimi.decode(tk[:, 1:])
            forcer.active = False
        pcm = np.concatenate(pcm).astype(np.float32) if pcm else np.zeros(0, np.float32)
        write_mono(out / f"{sid}.wav", pcm)
        np.savez_compressed(out / f"{sid}.npz", text_tokens=np.asarray(toks, np.int32), pcm=pcm.astype(np.float16))
        meta = {"id": sid, "path": str(p), "set": set_of(r["path"]), "kind": r["kind"], "script_id": r["script_id"], "pair_id": r.get("pair_id"),
                "sentence": sentence, "pieces": [tok.id_to_piece(t) for t in pieces], "tag_frame": cut, "cut_frame": cut, "floor_frames": args.floor_frames,
                "region_frame": s0, "piece_frames_rel": [f - s0 for f in piece_frames], "pace": args.pace, "tail_frames": args.tail_frames,
                "region_frames": len(toks), "free_audio_frames": t_floor - s0, "forced_missing": forcer.missing, "text_tokens_match": toks == [layout.get(t, PAD) for t in range(s0, total)],
                "sample_seed": args.sample_seed, "model": args.hf_repo + (" + LoRA " + args.lora_weight if args.lora_weight else "")}
        (out / f"{sid}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        done += 1
        print(f"[{done}/{len(sel)}] {sid}: tag {cut}, {len(pieces)} pieces, region {len(toks)} frames, {time.time() - ts:.1f} s | {sentence}", flush=True)
    print(f"== generation done: {done} samples in {time.time() - t0:.0f} s", flush=True)

    # ASR check of every recording in --out (also the ones from earlier runs)
    from gemini_to_fdb import Aligner  # noqa: E402
    al = Aligner(args.asr_model, args.device)
    stats = collections.Counter()
    wers = []
    for jp in sorted(out.glob("*.json")):
        if jp.name in ("summary.json",):
            continue
        meta = json.loads(jp.read_text(encoding="utf-8"))
        if "asr" in meta and not args.overwrite:
            stats["ok" if meta["ok"] else "rejected"] += 1
            wers.append(meta["wer"])
            continue
        words, _, dur = al.words(out / f"{meta['id']}.wav", merge_gap=1.0)
        ref, hyp = norm_words(meta["sentence"]), norm_words(" ".join(w["text"] for w in words))
        e = wer(ref, hyp)
        meta["asr"] = words
        meta["asr_text"] = " ".join(w["text"] for w in words)
        meta["wer"] = round(e, 3)
        meta["speech_start_s"] = words[0]["timestamp"][0] if words else None
        meta["speech_end_s"] = words[-1]["timestamp"][1] if words else None
        meta["region_s"] = round(dur, 2)
        NEG = {"can't", "cannot", "don't", "doesn't", "won't", "not", "no", "unable", "isn't", "aren't", "couldn't", "never"}
        meta["neg_kept"] = (not (set(ref) & NEG)) or bool(set(hyp) & NEG)
        meta["ok"] = bool(words) and e <= args.wer_max and meta["neg_kept"]
        jp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        log.write(json.dumps(meta, ensure_ascii=False) + "\n")
        stats["ok" if meta["ok"] else ("rejected: negation lost" if not meta["neg_kept"] else "rejected: wer")] += 1
        wers.append(e)
    log.close()
    summary = {"design": "design/dialogue_test.md section 32.1", "list": args.list, "table": args.table, "n_requested": args.n, "seed": args.seed,
               "selected": len(sel), "stats": dict(stats), "wer_max": args.wer_max,
               "wer": {"median": round(float(np.median(wers)), 3), "p90": round(float(np.percentile(wers, 90)), 3)} if wers else {},
               "settings": {"floor_frames": args.floor_frames, "pace": args.pace, "tail_frames": args.tail_frames, "free_tail_frames": args.free_tail_frames, "asr_model": args.asr_model, "sample_seed": args.sample_seed},
               "model": args.hf_repo + (" + LoRA " + args.lora_weight if args.lora_weight else "")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
