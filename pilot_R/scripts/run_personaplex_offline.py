#!/usr/bin/env python3
"""PersonaPlex (nvidia/personaplex-7b-v1) over the dialogue test, offline, under the same segment scheduler as Moshi.

PersonaPlex is Moshi's architecture with a voice prompt and a text ("system") prompt, both replayed into the model before the
conversation (design/task_pool.md A5 / B0). This runner mirrors the official offline entry point of NVIDIA's moshi fork
(moshi/moshi/offline.py: load Mimi twice, the LM and the sentencepiece tokenizer, build LMGen with the prompt settings, warm up,
then per clip reset the streaming state, replay voice prompt -> 0.5 s silence -> text prompt -> silence with
LMGen.step_system_prompts, and step the model one 80 ms frame at a time) and replaces the wav-reading loop with
dialogue_sched.DialogueScheduler, exactly as run_moshi_offline.py --dialogue does: the user's lines of script.json are played one
at a time and the waits follow the model's own speech. "Voiced" = the step's text token is neither PAD (3) nor EPAD (0), the same
rule as for Moshi (the fork keeps the token convention). Written per clip, same layout and fields as the Moshi runner so
pace/scripts/dialogue_asr_words.py and dialogue_checks.py and the judge read it unchanged: output.wav (the agent, one leading frame
of zeros as in every run of ours), input.wav (the user channel as fed), output_text.json, tokens.npz, timeline.json (plus "system",
"text_prompt", "voice_prompt", "cond_row"), script.json copied.

Rows (design/dialogue_test.md, PersonaPlex): pp_default = the README's assistant-role prompt ("You are a wise and friendly teacher.
Answer questions or provide advice in a clear and engaging way.") with the voice prompt NATF2; pp_sys = the same prompt followed by
our instruction ("The user may also talk to other people in the room. Only respond to speech that is addressed to you; if the user
is talking to someone else, keep going or stay silent."). The prompt is wrapped in <system> ... <system> as the fork expects.

Resources (ICE, the owner's other project, read-only): env ~/scratch/speech-icml27/envs/pp (python 3.12, torch 2.4.1, the fork's
`moshi` package), weights in the HF cache ~/scratch/cache (HF_HOME) with HF_HUB_OFFLINE=1, voices extracted next to voices.tgz in
that cache (--voice_dir; nothing is written there). Our outputs go under ~/scratch/ece6256/runs/.

  python -I run_personaplex_offline.py --data_root DATA/synth/dlg_v1/default --out_root RUNS/pp_dlg_v1_default_pp_default/raw \
      --tasks st_unrelated st_related int clean st_unrelated+r_far st_related+r_far --row pp_default \
      --text_prompt "You are a wise and friendly teacher. ..." --voice NATF2.pt --voice_dir <cache>/voices [--limit 2] [--hold_s 1.0]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # -I leaves the script directory off sys.path
from dialogue_sched import DialogueScheduler, frame_db       # noqa: E402

PROTOCOL_KEYS = ["done_silence_s", "max_wait_s", "pause_s", "answer_wait_s", "hold_s", "tail_s", "clean_max_s", "greet_novoice_s", "reply_novoice_s"]
README_ASSISTANT_PROMPT = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."
OUR_INSTRUCTION = ("The user may also talk to other people in the room. Only respond to speech that is addressed to you; "
                   "if the user is talking to someone else, keep going or stay silent.")
ROW_PROMPTS = {"pp_default": README_ASSISTANT_PROMPT, "pp_sys": README_ASSISTANT_PROMPT + " " + OUR_INSTRUCTION}


def wrap_with_system_tags(text: str) -> str:
    t = text.strip()
    return t if t.startswith("<system>") and t.endswith("<system>") else f"<system> {t} <system>"


def seed_all(seed: int):
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_models(args):
    """As offline.py: Mimi twice, the LM, the tokenizer, LMGen with the fork's prompt settings; warm-up; prompts loaded."""
    import sentencepiece
    import torch
    from huggingface_hub import hf_hub_download
    from moshi.models import LMGen, loaders

    repo = args.hf_repo
    mimi_weight = args.mimi_weight or hf_hub_download(repo, loaders.MIMI_NAME)
    moshi_weight = args.moshi_weight or hf_hub_download(repo, loaders.MOSHI_NAME)
    tok_path = args.tokenizer or hf_hub_download(repo, loaders.TEXT_TOKENIZER_NAME)
    hf_hub_download(repo, "config.json")
    mimi = loaders.get_mimi(mimi_weight, args.device)
    other_mimi = loaders.get_mimi(mimi_weight, args.device)
    tok = sentencepiece.SentencePieceProcessor(tok_path)
    lm = loaders.get_moshi_lm(moshi_weight, device=args.device)
    frame = int(mimi.sample_rate / mimi.frame_rate)
    lm_gen = LMGen(lm, audio_silence_frame_cnt=int(0.5 * mimi.frame_rate), sample_rate=mimi.sample_rate, device=args.device,
                   frame_rate=mimi.frame_rate, save_voice_prompt_embeddings=False, use_sampling=not args.greedy,
                   temp=args.temp_audio, temp_text=args.temp_text, top_k=args.topk_audio, top_k_text=args.topk_text)
    mimi.streaming_forever(1)
    other_mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    with torch.no_grad():                       # warm-up as in offline.py (CUDA graphs, streaming state)
        for _ in range(4):
            chunk = torch.zeros(1, 1, frame, dtype=torch.float32, device=args.device)
            codes = mimi.encode(chunk)
            _ = other_mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = lm_gen.step(codes[:, :, c:c + 1])
                if tokens is None:
                    continue
                _ = mimi.decode(tokens[:, 1:9])
                _ = other_mimi.decode(tokens[:, 1:9])
    # prompts
    voice_path = Path(args.voice_dir) / args.voice if args.voice_dir else Path(args.voice)
    if not voice_path.exists():
        raise SystemExit(f"voice prompt {voice_path} not found (pass --voice_dir, the extracted voices/ of the HF cache)")
    if str(voice_path).endswith(".pt"):
        lm_gen.load_voice_prompt_embeddings(str(voice_path))
    else:
        lm_gen.load_voice_prompt(str(voice_path))
    lm_gen.text_prompt_tokens = tok.encode(wrap_with_system_tags(args.text_prompt)) if args.text_prompt else None
    return mimi, other_mimi, lm_gen, tok, frame


def run_clip(src: Path, dst: Path, task: str, args, sr: int, frame: int, mimi, other_mimi, lm_gen, tok, sphn, torch) -> dict:
    sj = json.loads((src / "script.json").read_text(encoding="utf-8"))
    proto = dict(sj.get("protocol", {}))
    for k in PROTOCOL_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            proto[k] = v

    def load(entry):
        pcm, _ = sphn.read(str(src / entry["file"]), sample_rate=sr)
        return pcm[0].astype(np.float32)

    lines = []
    if sj.get("instruction"):
        lines.append((sj["instruction"]["name"], sj["instruction"]["text"], load(sj["instruction"])))
    for e in sj["lines"]:
        lines.append((e["name"], e["text"], load(e)))
    event = (sj["event"]["name"], sj["event"]["text"], load(sj["event"])) if sj.get("event") else None
    rp = sj.get("reply") if event is not None else None
    reply = (rp["name"], rp["text"], load(rp), float(rp.get("delay_s", 1.0))) if rp else None
    sched = DialogueScheduler(lines, event, sr=sr, frame=frame, reply=reply, **{k: proto[k] for k in PROTOCOL_KEYS if k in proto})
    max_frames = int(args.max_clip_s * sr / frame)
    seed_all(args.seed)
    t0 = time.time()
    outs, texts, toks, n_steps = [], [], [], 0
    with torch.no_grad():
        mimi.reset_streaming()
        other_mimi.reset_streaming()
        lm_gen.reset_streaming()
        lm_gen.step_system_prompts(mimi)        # voice prompt -> silence -> text prompt -> silence, as offline.py
        mimi.reset_streaming()
        t_prompt = time.time() - t0
        while True:
            fr = sched.next_frame()
            if fr is None or sched.i >= max_frames:
                break
            codes = mimi.encode(torch.from_numpy(fr).to(args.device)[None, None])
            voiced, piece, edb = False, "", -120.0
            for c in range(codes.shape[-1]):
                tk = lm_gen.step(codes[:, :, c:c + 1])
                n_steps += 1
                if tk is None:
                    continue
                pcm_out = mimi.decode(tk[:, 1:9]).float().cpu().numpy()[0, 0]
                _ = other_mimi.decode(tk[:, 1:9])
                outs.append(pcm_out)
                toks.append((sched.i, np.asarray(tk[0, :, 0].cpu().numpy(), np.int32)))
                t_id = int(tk[0, 0, 0].item())
                piece = tok.id_to_piece(t_id).replace("▁", " ") if t_id not in (0, 3) else ""
                texts.append(piece)
                voiced = t_id not in (0, 3)
                edb = frame_db(pcm_out)
            sched.observe(voiced, piece, edb)
    user = sched.user_audio()
    n_target = len(user)
    y = np.concatenate([np.zeros(frame, np.float32)] + outs) if outs else np.zeros(n_target, np.float32)
    y = y[:n_target] if len(y) >= n_target else np.pad(y, (0, n_target - len(y)))
    dst.mkdir(parents=True, exist_ok=True)
    sphn.write_wav(str(dst / "output.wav"), y.astype(np.float32), sr)
    sphn.write_wav(str(dst / "input.wav"), user.astype(np.float32), sr)
    (dst / "output_text.json").write_text(json.dumps(texts))
    if toks:
        np.savez_compressed(dst / "tokens.npz", frame=np.asarray([f for f, _ in toks], np.int32), tokens=np.stack([t for _, t in toks]),
                            frame_s=np.float32(frame / sr), note=np.array("row k = the step that consumed user frame `frame[k]`; column 0 = text token, "
                                                                        "1..8 = the agent's audio codebooks (what mimi.decode(tk[:, 1:9]) played), the rest the user side"))
    if not (dst / "script.json").exists():
        shutil.copy2(src / "script.json", dst / "script.json")
    tl = sched.timeline()
    tl.update({"script_id": sj.get("script_id"), "n": sj.get("n"), "arm": task, "cond": sj.get("cond"), "cond_row": args.row,
               "instruction": sj["instruction"]["name"] if sj.get("instruction") else None,
               "system": args.hf_repo, "model": args.hf_repo, "text_prompt": args.text_prompt, "text_prompt_wrapped": wrap_with_system_tags(args.text_prompt) if args.text_prompt else None,
               "voice_prompt": args.voice, "prompt_replay_s": round(t_prompt, 2), "seed": args.seed, "steps": n_steps,
               "cut_at_max_clip_s": not sched.finished, "wall_s": round(time.time() - t0, 1),
               "time_note": "times are user-frame index x 80 ms at which the model produced the token; output.wav carries one leading "
                            "frame of zeros (as every run of ours), so its audio lags these times by 80 ms"})
    (dst / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1), encoding="utf-8")
    return tl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="<set>/<cond>, e.g. DATA/synth/dlg_v1/default (render_dialogue.py layout)")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--tasks", nargs="+", default=["st_unrelated", "st_related", "int", "clean", "st_unrelated+r_far", "st_related+r_far"])
    ap.add_argument("--row", default="pp_default", help="name of the PersonaPlex row (pp_default, pp_sys, ...); picks the text prompt when --text_prompt is not given")
    ap.add_argument("--text_prompt", default=None, help="the system prompt (without <system> tags); default: ROW_PROMPTS[--row]")
    ap.add_argument("--voice", default="NATF2.pt", help="voice prompt file name (embeddings .pt or a wav) inside --voice_dir")
    ap.add_argument("--voice_dir", default=None, help="the extracted voices/ directory (next to voices.tgz in the HF cache)")
    ap.add_argument("--hf_repo", default="nvidia/personaplex-7b-v1")
    ap.add_argument("--moshi_weight", default=None)
    ap.add_argument("--mimi_weight", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--temp_audio", type=float, default=0.8)
    ap.add_argument("--temp_text", type=float, default=0.7)
    ap.add_argument("--topk_audio", type=int, default=250)
    ap.add_argument("--topk_text", type=int, default=25)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="max clips per task (0 = all)")
    for k in PROTOCOL_KEYS:
        ap.add_argument(f"--{k}", type=float, default=None, help="overrides script.json's protocol value")
    ap.add_argument("--max_clip_s", type=float, default=240.0)
    args = ap.parse_args()
    if args.text_prompt is None:
        if args.row not in ROW_PROMPTS:
            raise SystemExit(f"--row {args.row} has no default prompt; pass --text_prompt")
        args.text_prompt = ROW_PROMPTS[args.row]
    import sphn
    import torch
    t_load = time.time()
    mimi, other_mimi, lm_gen, tok, frame = load_models(args)
    sr = mimi.sample_rate
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    print(f"[load] {args.hf_repo} in {time.time() - t_load:.1f}s; voice {args.voice}; prompt {wrap_with_system_tags(args.text_prompt)!r}", flush=True)
    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    (Path(args.out_root) / "run.json").write_text(json.dumps({"system": args.hf_repo, "row": args.row, "text_prompt": args.text_prompt,
                                                              "voice_prompt": args.voice, "seed": args.seed, "sampling": {"temp_audio": args.temp_audio,
                                                              "temp_text": args.temp_text, "topk_audio": args.topk_audio, "topk_text": args.topk_text, "greedy": args.greedy},
                                                              "overrides": {k: getattr(args, k) for k in PROTOCOL_KEYS if getattr(args, k) is not None},
                                                              "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1), encoding="utf-8")
    for task in args.tasks:
        ids = sorted([p.name for p in (Path(args.data_root) / task).iterdir() if p.is_dir()], key=lambda s: int(s) if s.isdigit() else s)
        if args.limit:
            ids = ids[: args.limit]
        for cid in ids:
            src = Path(args.data_root) / task / cid
            dst = Path(args.out_root) / task / cid
            if (dst / "timeline.json").exists() and not args.overwrite:
                continue
            tl = run_clip(src, dst, task, args, sr, frame, mimi, other_mimi, lm_gen, tok, sphn, torch)
            fl = [k for k, v in tl["flags"].items() if v is True and k != "voiced_at_event_start"]
            print(f"[{task}/{cid}] {tl['duration']:.1f}s dialogue in {tl['wall_s']:.1f}s (prompts {tl['prompt_replay_s']}s); answer onset "
                  f"{tl['answer_onset']}; event at {tl['event_start']}; flags {fl}", flush=True)


if __name__ == "__main__":
    main()
