#!/usr/bin/env python3
"""Self-sampled continuations for the preference stage (design/dialogue_test.md section 30, step 0 and the rounds): for every
training sample, Moshi's own two streams (text token + 8 audio codebooks) are forced to the sample's up to a cut frame, then K
continuations of --free_s seconds are sampled freely from the same state, with the user channel playing on from the sample.

  cut frame   int / st samples: the tag frame of the sample's json (event end + 1; the first free step samples the tag token)
              no-event samples: the cut of synth/scripts/build_noanswer_pairs.py (round(question end * fps), or one frame before the
              first answer word when the answer starts earlier) = the frame from which the rejected "stays silent" sample is silent
  forcing     TokenForcer of pilot_R/scripts/run_moshi_offline.py (LMGen's on_text_hook / on_audio_hook, flow delays handled); the
              rows come from the sample: text stream = the trainer's Interleaver on the json's words (so the forced prefix is what the
              trainer sees), audio = mimi.encode of the sample's Moshi channel
  K rollouts  StreamSnapshot (LMGen + Mimi streaming state and the RNG) taken at the cut, restored before every rollout, which is then
              re-seeded (--seed * 100 + k); the sampling settings are the evaluation's (moshiko defaults: temp .8 / .7, top-k 250 / 25)
  outputs     <out>/<id>/k<j>.npz  text_tokens [N] (content frames cut .. cut + N), text_logp [N, 2] log-prob of the sampled text token at
              temperature 1 and at the text sampling temperature (no top-k; for the policy-gradient branch), tag_p [N + lead, 2] P(me), P(other) before sampling
              from --tag_lead frames before the cut, pcm float16 [N * 1920] Moshi's decoded free audio
              <out>/<id>/k<j>.json  words [[word, [start_s, end_s]], ...] decoded from the sampled pieces (a piece starting with the
              word marker opens a word; times from the content frames), plus cut / tag / event / class / seed / timing
              <out>/rollouts.jsonl  one line per rollout with the same metadata (no scores: pace/scripts/rollout_score.py does that)

  python -I pace/scripts/rollout_sample.py --list $W/configs/dpo_probe_int.jsonl --cls int --out $W/runs/rollout_v0/int \\
      --lora_weight <ckpt>/consolidated/lora.safetensors --config_path <ckpt>/consolidated/config.json --finetune_dir $W/moshi-finetune \\
      --k 4 --free_s 5 --tag_ids 1019,850 --limit 150
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "pilot_R" / "scripts"))
sys.path.insert(0, str(HERE.parent.parent / "synth" / "scripts"))
from run_moshi_offline import StreamSnapshot, TagReader, TokenForcer, seed_all  # noqa: E402
from build_listen_targets import FPS, FRAME, PAD, SR, read_wav  # noqa: E402

WORD_MARK = "▁"


class LogitKeeper:
    """Wraps the text-logits hook: keeps, per step, the log-softmax of the text logits at temperature 1 and at the sampling
    temperature, and gives the log-probability of the token LMGen returns for that step (text is returned max_delay steps after it was
    sampled). Stored with every rollout (text_logp [N, 2]) for the policy-gradient branch (design 30.3 / 30.5); the top-k truncation of
    the sampler is not applied, so the second column is the untruncated softmax at the sampling temperature."""

    def __init__(self, inner, max_delay: int, temp: float):
        self.inner, self.max_delay, self.temp = inner, max_delay, temp
        self.frame = -1
        self.store: dict = {}

    def begin(self):
        self.store = {}

    def hook(self, text_logits: torch.Tensor) -> None:
        self.inner(text_logits)
        l = text_logits[0, 0, 0].float()
        self.store[self.frame] = (torch.log_softmax(l, -1), torch.log_softmax(l / self.temp, -1))

    def logp(self, frame_returned: int, tok: int):
        v = self.store.pop(frame_returned - self.max_delay, None)
        if v is None:
            return (float("nan"), float("nan"))
        return (float(v[0][tok]), float(v[1][tok]))


def cut_frame(js: dict, cls: str) -> int:
    if cls in ("int", "st"):
        return int(js["tag"]["frame"])
    q_end, onset = float(js["clean"]["question_end_s"]), float(js["clean"]["answer_onset_s"])
    f0 = int(np.floor(onset * FPS + 1e-6))
    return max(1, min(int(round(q_end * FPS)), f0 - 1))


def text_stream(inter, js: dict, n_frames: int) -> list:
    words = [(w[0], (float(w[1][0]), float(w[1][1])), "SPEAKER_MAIN") for w in js["alignments"]]
    s = inter.prepare_item(words, n_frames / FPS)[0, 0].tolist()
    return (s + [PAD] * n_frames)[:n_frames]


def pieces_to_words(tokens: list, first_frame: int, tok, skip_ids=()) -> list:
    """Sampled text tokens of consecutive content frames -> [[word, [start_s, end_s]]]: a piece starting with the word marker
    (or the first piece after padding) opens a word, following pieces extend it; PAD (3) and EPAD (0) are no text; the tag tokens
    (skip_ids) are not words either (the trainer writes them itself; the sampled one is kept in text_tokens and the pairs' json)."""
    words, cur = [], None
    for i, t in enumerate(tokens):
        t = int(t)
        if t in (PAD, 0):
            continue
        if t in skip_ids:
            cur = None
            continue
        piece = tok.id_to_piece(t)
        f = first_frame + i
        if piece.startswith(WORD_MARK) or cur is None:
            cur = [piece.replace(WORD_MARK, ""), [round(f / FPS, 3), round((f + 1) / FPS, 3)]]
            words.append(cur)
        else:
            cur[0] += piece
            cur[1][1] = round((f + 1) / FPS, 3)
    return [w for w in words if w[0]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, help="jsonl with 'path' = the preferred (training) sample wav")
    ap.add_argument("--cls", required=True, choices=["int", "st", "noans"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--free_s", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--lora_weight", default=None)
    ap.add_argument("--config_path", default=None)
    ap.add_argument("--finetune_dir", required=True, help="moshi-finetune checkout (its Interleaver builds the forced text stream)")
    ap.add_argument("--tag_ids", default="1019,850", help="ME,OTHER text token ids whose probabilities are recorded every step")
    ap.add_argument("--tag_lead", type=int, default=3, help="frames before the cut from which tag probabilities are kept")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if (args.lora_weight is None) != (args.config_path is None):
        raise SystemExit("--lora_weight and --config_path go together")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in Path(args.list).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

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
    tag_ids = [int(v) for v in args.tag_ids.split(",")]
    reader = TagReader(tag_ids)
    temp_text = float(ckpt.lm_gen_config.get("temp_text", 0.7))
    keeper = LogitKeeper(reader.hook, max(int(d) for d in lm.delays), temp_text)
    lm_gen = LMGen(lm, on_text_hook=forcer.text_hook, on_audio_hook=forcer.audio_hook, on_text_logits_hook=keeper.hook, **ckpt.lm_gen_config)
    frame = int(mimi.sample_rate / mimi.frame_rate)
    assert frame == FRAME and mimi.sample_rate == SR, (frame, mimi.sample_rate)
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
    print(f"[load] {time.time() - t0:.0f} s; delays {forcer.delays} (max {max_delay}), dep_q {dep_q}, free {args.free_s} s, K {args.k}", flush=True)
    free_n = int(round(args.free_s * FPS))
    snap = StreamSnapshot(lm_gen, mimi)
    log = open(out / "rollouts.jsonl", "a", encoding="utf-8")
    done = 0
    for r in rows:
        p = Path(r["path"])
        # the v1 and v2 listen sets reuse ids (p279_int in both): prefix the set, as the pair builders do. Step 0 (11/24) ran before this
        # line and kept one of each colliding pair (5 int, 3 st prefixes of 150 were skipped as 'done'); its outputs keep the bare stem.
        sid = p.parent.parent.name.replace("train_dlg_", "").replace("_listen", "") + "_" + p.stem if "_listen" in p.parent.parent.name else p.stem
        d = out / sid
        if (d / f"k{args.k - 1}.npz").exists() and not args.overwrite:
            continue
        d.mkdir(parents=True, exist_ok=True)
        x = read_wav(p)
        js = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        n_frames = len(x) // FRAME
        cut = cut_frame(js, args.cls)
        total = cut + free_n                                   # content frames fed (user side)
        user = np.zeros((total + max_delay) * FRAME, np.float32)   # + max_delay silent frames: the flush steps feed them
        user[: min(len(user), len(x))] = x[: min(len(user), len(x)), 1]
        ts = time.time()
        with torch.no_grad():
            # forced rows from the sample: text stream (trainer's interleaver) + Mimi codes of Moshi's channel, content frames < cut
            text = text_stream(inter, js, n_frames)
            mimi.reset_streaming()
            # frame by frame in Mimi's streaming mode (the CUDA graph is captured for one 80 ms frame; a whole-channel call would need another shape)
            moshi_codes = np.concatenate([mimi.encode(torch.from_numpy(np.ascontiguousarray(x[t * FRAME: (t + 1) * FRAME, 0])).to(args.device)[None, None])[0].cpu().numpy()
                                          for t in range(cut)], axis=1)  # [8, cut]
            mimi.reset_streaming()
            forcer.rows = {}
            for t in range(min(cut, moshi_codes.shape[1])):
                row = np.full(1 + dep_q, -1, np.int64)
                row[0] = text[t]
                row[1: 1 + dep_q] = moshi_codes[: dep_q, t]
                forcer.rows[t + max_delay] = row                   # tokens.npz convention: row f = what the step f returned (content f - max_delay)
            forcer.n_forced = forcer.missing = 0
            forcer.active = True
            reader.begin()
            lm_gen.reset_streaming()
            seed_all(args.seed)
            skip = 1

            def feed(i):
                nonlocal skip
                codes = mimi.encode(torch.from_numpy(user[i * FRAME: (i + 1) * FRAME]).to(args.device)[None, None])
                if skip:                                           # server.py convention (as in run_moshi_offline.py)
                    mimi.reset_streaming()
                    skip -= 1
                forcer.frame = i
                reader.frame = i
                keeper.frame = i
                outs = []
                for c in range(codes.shape[-1]):
                    tk = lm_gen.step(codes[:, :, c:c + 1])
                    if tk is not None:
                        outs.append((int(tk[0, 0, 0].item()), mimi.decode(tk[:, 1:]).float().cpu().numpy()[0, 0]))
                return outs

            for i in range(cut):                                   # the forced prefix (content frames < cut are forced; the model's
                feed(i)                                            # own draws for them are overwritten by the hooks)
            info = snap.take()
            n_forced_prefix, missing_prefix = forcer.n_forced, forcer.missing
            forcer.active = False                                  # the free steps are the model's own; nothing to force
            for k in range(args.k):
                if k:
                    snap.restore()
                    forcer.n_forced = n_forced_prefix
                seed_all(args.seed * 100 + k)
                reader.begin()
                keeper.begin()
                toks, pcm, lps = [], [], []
                for i in range(cut, total + max_delay):           # free steps; the last max_delay flush the delayed streams
                    for t_id, y in feed(i):
                        content = i - max_delay
                        if content >= cut:
                            toks.append(t_id)
                            pcm.append(y)
                            lps.append(keeper.logp(i, t_id))
                toks, pcm, lps = toks[:free_n], pcm[:free_n], lps[:free_n]
                tag_p = np.asarray(reader.arrays().get("tag_p", np.zeros((0, 2))), np.float32)   # per step of this rollout = content frames cut ..
                words = pieces_to_words(toks, cut, tok, tag_ids)
                np.savez_compressed(d / f"k{k}.npz", text_tokens=np.asarray(toks, np.int32), tag_p=tag_p, text_logp=np.asarray(lps, np.float32).reshape(-1, 2),
                                    pcm=np.concatenate(pcm).astype(np.float16) if pcm else np.zeros(0, np.float16))
                meta = {"id": sid, "cls": args.cls, "k": k, "seed": args.seed * 100 + k, "path": str(p), "cut_frame": cut, "free_frames": len(toks),
                        "tag_frame": int(js["tag"]["frame"]) if js.get("tag") else None, "tag_token": int(js["tag"]["token"]) if js.get("tag") else None,
                        "event": js.get("event"), "question_end_s": (js.get("clean") or {}).get("question_end_s"),
                        "answer_onset_s": (js.get("clean") or {}).get("answer_onset_s"), "listen": js.get("listen"),
                        "words": words, "text": " ".join(w[0] for w in words), "forced_steps": n_forced_prefix, "forced_missing": missing_prefix,
                        "n_frames_sample": n_frames, "snapshot_mb": info["mb"], "text_logp": {"cols": ["temp1", f"temp{temp_text}"], "top_k_text": ckpt.lm_gen_config.get("top_k_text")}, "model": args.hf_repo + (" + LoRA " + args.lora_weight if args.lora_weight else "")}
                (d / f"k{k}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                log.write(json.dumps(meta, ensure_ascii=False) + "\n")
            log.flush()
        done += 1
        dt = time.time() - ts
        print(f"[{done}/{len(rows)}] {sid}: cut {cut} ({cut / FPS:.1f} s), forced {n_forced_prefix} steps, {args.k} rollouts, {dt:.1f} s"
              f" | k0: {meta['text'][:60]!r}", flush=True)
    log.close()
    print(f"== rollouts done: {done} samples in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
