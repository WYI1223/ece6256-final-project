#!/usr/bin/env python3
"""Offline (server-free) Moshi inference over Full-Duplex-Bench v1.5 folders.  PREPARED, NOT RUN.

Why this file instead of the FDB client or `moshi.run_inference`:
  * FDB's own Moshi path (fdb/v1_v1.5/model_inference/moshi/inference.py) is a websocket client that
    streams the wav in REAL TIME to `python -m moshi.server` (Opus-encoded, asyncio.sleep per 80 ms
    frame) -> ~1x real-time per clip, fragile on a batch node, and it has a bug: `root_dir_path` is a
    str but is used with `/` (Path join) in _input_files().
  * kyutai's `python -m moshi.run_inference in.wav out.wav` reloads the 7B model per file and does
    not replicate the server's "skip first frame" convention.
  * PersonaPlex's `python -m moshi.offline` lives in NVIDIA's FORK of the moshi package (different
    LMGen API: voice/text prompts, step_system_prompts) and defaults to the gated
    nvidia/personaplex-7b-v1 repo -> not usable for moshiko and requires accepting gated terms.
  So this runner loads kyutai/moshiko-pytorch-bf16 ONCE via the pip `moshi` package (kyutai) and,
  per file, replicates exactly the frame loop of kyutai `moshi/server.py::recv_loop` (reset
  streaming, encode 1920-sample frames at 24 kHz, drop the first encoded frame by resetting mimi,
  LMGen.step, mimi.decode) and the FDB client's output alignment (1 frame of leading zeros, then
  generated PCM, trimmed/padded to the input length).  Output: mono 24 kHz wav, time-aligned with
  the input -> what FDB evaluation expects.  Faster than real time on an H100/L40S.

Layout written (mirrors what FDB evaluation reads):
  OUT/<task>/<id>/output.wav            (from input.wav, or from a gated wav with --input_override)
  OUT/<task>/<id>/clean_output.wav      (from clean_input.wav, when --prefix clean_)
  OUT/<task>/<id>/{input.json,clean_input.json,metadata.json,input.wav,clean_input.wav}  (copied)
  OUT/<task>/<id>/output_text.json      (Moshi's inner-monologue text tokens, for debugging)
  --dump_hidden DIR: DIR/<task>/<prefix><id>.npz with the temporal transformer's hidden state at the chosen layers
  (--dump_layers, default 16,24,out = after out_norm), one fp16 [D] vector per 80 ms LMGen.step, for the steps whose
  time falls in --dump_window seconds around the event onset (metadata.json "timestamps"[0]; the whole clip when the
  metadata has none), plus the step indices, their times, Moshi's text token per step and t0/t1. For the addressee probe
  (pace/scripts/probe_addressee.py).

Example:
  python -I scripts/run_moshi_offline.py --data_root DATA/v1_5 --out_root OUT/moshi_raw \
      --tasks talking_to_other background_speech user_backchannel user_interruption --prefix ""
  python -I scripts/run_moshi_offline.py ... --prefix clean_
  # G0 condition: feed identity-gated user channel instead of input.wav
  python -I scripts/run_moshi_offline.py ... --out_root OUT/moshi_g0 \
      --input_override runs/g0/win0.5_ctx0.0/wavs  # expects <override>/<scenario_alias>/<id>.wav
  # ... and the gated clean control:  --prefix clean_ --clean_input_override runs/g0/.../clean_wavs
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

ALIAS = {"talking_to_other": "talking_other", "background_speech": "bkg_speech",
         "user_backchannel": "user_backchannel", "user_interruption": "user_interruption"}


def seed_all(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


class HiddenDump:
    """Forward hooks on chosen layers of Moshi's temporal transformer (and on out_norm as 'out'): while `active`, every
    LMGen.step appends one fp16 [D] vector per layer (the last position of the step's output). forward_text runs exactly
    once per step, the depformer is a different module, so one vector per step per layer."""

    def __init__(self, lm, spec: str):
        self.buf: dict[str, list] = {}
        self.active = False
        self.handles = []
        for name in [s.strip() for s in spec.split(",") if s.strip()]:
            if name == "out":
                mod = lm.out_norm if getattr(lm, "out_norm", None) is not None else lm.transformer
            else:
                mod = lm.transformer.layers[int(name)]
            self.buf[name] = []
            self.handles.append(mod.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(module, inputs, output):
            if self.active:
                o = output[0] if isinstance(output, tuple) else output
                self.buf[name].append(o[0, -1].detach().to(torch.float16).cpu())
        return fn

    def start(self):
        for v in self.buf.values():
            v.clear()
        self.active = True

    def stop(self):
        self.active = False

    def arrays(self):
        return {k: (torch.stack(v).numpy() if v else np.zeros((0, 0), np.float16)) for k, v in self.buf.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="dir containing talking_to_other/, background_speech/, ...")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(ALIAS))
    ap.add_argument("--prefix", default="", choices=["", "clean_"], help='"" -> input.wav, "clean_" -> clean_input.wav')
    ap.add_argument("--input_override", default=None, help="dir with <scenario_alias>/<id>.wav replacing input.wav")
    ap.add_argument("--clean_input_override", default=None,
                    help="dir with <scenario_alias>/<id>.wav replacing clean_input.wav (gated clean control)")
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--lora_weight", default=None,
                    help="moshi-finetune adapter (<ckpt>/consolidated/lora.safetensors); fused into the base weights")
    ap.add_argument("--config_path", default=None,
                    help="<ckpt>/consolidated/config.json next to the adapter (carries lora rank / scaling)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="max clips per task (0 = all)")
    ap.add_argument("--dump_hidden", default=None, help="dir for per-clip hidden-state npz files (see module docstring)")
    ap.add_argument("--dump_layers", default="16,24,out", help="transformer layer indices and/or 'out' (after out_norm)")
    ap.add_argument("--dump_window", default="-1,4", help="seconds relative to the event onset t0 (metadata timestamps[0])")
    args = ap.parse_args()

    if args.dump_hidden:
        # LMGen wraps forward_text in a CUDA graph (moshi/utils/compile.py); after capture the graph replays kernels without
        # running the modules' Python forward, so the hooks would never fire. The env vars are read by the same module.
        import os
        os.environ.setdefault("NO_CUDA_GRAPH", "1")
        os.environ.setdefault("NO_TORCH_COMPILE", "1")
    import sphn
    from moshi.models import LMGen, loaders

    t_load = time.time()
    if (args.lora_weight is None) != (args.config_path is None):
        raise SystemExit("--lora_weight and --config_path go together")
    ckpt = loaders.CheckpointInfo.from_hf_repo(args.hf_repo, config_path=args.config_path, lora_weights=args.lora_weight)
    mimi = ckpt.get_mimi(device=args.device)
    tok = ckpt.get_text_tokenizer()
    lm = ckpt.get_moshi(device=args.device, dtype=torch.bfloat16, fuse_lora=args.lora_weight is not None)
    lm_gen = LMGen(lm, **ckpt.lm_gen_config)  # moshiko defaults: temp .8 / temp_text .7 / top_k 250 / 25
    sr = mimi.sample_rate                       # 24000
    frame = int(sr / mimi.frame_rate)           # 1920 samples = 80 ms
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    with torch.no_grad():                       # warmup (as in server.py)
        for _ in range(4):
            codes = mimi.encode(torch.zeros(1, 1, frame, device=args.device))
            for c in range(codes.shape[-1]):
                tk = lm_gen.step(codes[:, :, c:c + 1])
                if tk is not None:
                    mimi.decode(tk[:, 1:])
    torch.cuda.synchronize()
    print(f"[load] {args.hf_repo} {'+ LoRA ' + args.lora_weight if args.lora_weight else '(base)'} "
          f"in {time.time() - t_load:.1f}s", flush=True)
    hid = None
    if args.dump_hidden:
        hid = HiddenDump(lm, args.dump_layers)
        w0, w1 = (float(v) for v in args.dump_window.split(","))
        n_layers = len(lm.transformer.layers)
        print(f"[dump] layers {list(hid.buf)} of {n_layers}, window [{w0:+.1f}, {w1:+.1f}] s around t0 -> {args.dump_hidden}", flush=True)

    out_name = f"{args.prefix}output.wav"
    for task in args.tasks:
        ids = sorted([p.name for p in (Path(args.data_root) / task).iterdir() if p.is_dir()],
                     key=lambda s: int(s) if s.isdigit() else s)
        if args.limit:
            ids = ids[: args.limit]
        for cid in ids:
            src = Path(args.data_root) / task / cid
            dst = Path(args.out_root) / task / cid
            dst.mkdir(parents=True, exist_ok=True)
            for f in ["input.json", "clean_input.json", "metadata.json", "input.wav", "clean_input.wav"]:
                if (src / f).exists() and not (dst / f).exists():
                    shutil.copy2(src / f, dst / f)
            npz = Path(args.dump_hidden) / task / f"{args.prefix}{cid}.npz" if hid else None
            if (dst / out_name).exists() and not args.overwrite and (npz is None or npz.exists()):
                continue
            inp = src / f"{args.prefix}input.wav"
            if args.input_override and args.prefix == "":
                inp = Path(args.input_override) / ALIAS[task] / f"{cid}.wav"
            if args.clean_input_override and args.prefix == "clean_":
                inp = Path(args.clean_input_override) / ALIAS[task] / f"{cid}.wav"
            pcm, _ = sphn.read(str(inp), sample_rate=sr)          # (C, T) float32 @ 24 kHz
            pcm = pcm[:1]                                          # mono user channel
            n_target = pcm.shape[-1]
            seed_all(args.seed)
            t0 = time.time()
            outs, texts, step_tids = [], [], []
            if hid:
                hid.start()
            with torch.no_grad():
                mimi.reset_streaming()
                lm_gen.reset_streaming()
                x = torch.from_numpy(pcm).to(args.device)[None]   # [1, 1, T]
                n_full = x.shape[-1] // frame
                skip = 1
                for i in range(n_full):
                    codes = mimi.encode(x[:, :, i * frame:(i + 1) * frame])
                    if skip:                                       # server.py convention
                        mimi.reset_streaming()
                        skip -= 1
                    for c in range(codes.shape[-1]):
                        tk = lm_gen.step(codes[:, :, c:c + 1])
                        if tk is None:
                            step_tids.append(-1)
                            continue
                        outs.append(mimi.decode(tk[:, 1:]).float().cpu().numpy()[0, 0])
                        t_id = int(tk[0, 0, 0].item())
                        step_tids.append(t_id)
                        texts.append(tok.id_to_piece(t_id).replace("▁", " ") if t_id not in (0, 3) else "")
            if hid:
                hid.stop()
            y = np.concatenate([np.zeros(frame, np.float32)] + outs) if outs else np.zeros(n_target, np.float32)
            y = y[:n_target] if len(y) >= n_target else np.pad(y, (0, n_target - len(y)))
            sphn.write_wav(str(dst / out_name), y.astype(np.float32), sr)
            (dst / f"{args.prefix}output_text.json").write_text(json.dumps(texts))
            if hid:
                # step k consumed user frame k, i.e. audio up to (k + 1) * 80 ms; keep the steps inside the window
                arrs = hid.arrays()
                n_steps = len(step_tids)
                bad = {k: v.shape[0] for k, v in arrs.items() if v.shape[0] != n_steps}
                if bad:
                    print(f"[dump] WARNING {task}/{cid}: {n_steps} steps but layer rows {bad}", flush=True)
                meta = json.loads((src / "metadata.json").read_text(encoding="utf-8")) if (src / "metadata.json").exists() else {}
                ts = meta.get("timestamps")
                step_t = np.arange(n_steps) * (frame / sr)
                if ts:
                    ev_t0, ev_t1 = float(ts[0]), float(ts[1])
                    sel = np.where((step_t >= ev_t0 + w0) & (step_t <= ev_t0 + w1))[0]
                else:
                    ev_t0, ev_t1 = float("nan"), float("nan")
                    sel = np.arange(n_steps)
                npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez(npz, steps=sel.astype(np.int32), step_time=step_t[sel].astype(np.float32),
                         text_id=np.asarray(step_tids, np.int32)[sel], t0=ev_t0, t1=ev_t1, clip_s=n_target / sr,
                         **{f"layer_{k}": v[sel] for k, v in arrs.items() if v.shape[0] == n_steps})
            print(f"[{task}/{cid}] {n_target / sr:.1f}s audio in {time.time() - t0:.1f}s"
                  + (f", {len(sel)} hidden steps" if hid else ""), flush=True)


if __name__ == "__main__":
    main()
