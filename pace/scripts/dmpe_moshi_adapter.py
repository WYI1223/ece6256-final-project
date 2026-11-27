"""Moshi (kyutai/moshiko-pytorch-bf16, optionally + a moshi-finetune LoRA) behind the official Duplex-MPE model interface
(github step-out/Duplex-MPE, examples/dummy_model.py): `factory(config)` loads the weights once and returns a callable that
creates fresh conversation state; the stream exposes `sr`, `out_sr` and `feed(audio) -> audio` of the same length.
Design 40.1 / 40.11 (sealed external test 1).

The model side is the same as pilot_R/scripts/run_moshi_offline.py (the FDB v1.5 path of design 37.4-37.8): one
CheckpointInfo.from_hf_repo(..., config_path, lora_weights) load with fuse_lora, the checkpoint's own lm_gen_config (moshiko
defaults: temperature .8 / .7, top-k 250 / 25), mimi.streaming_forever(1) / lm_gen.streaming_forever(1), four warm-up frames,
and per conversation reset_streaming() with the server.py convention of resetting mimi after the first encoded frame.
Only the clock differs, because the official scheduler is reactive (after T it waits for the model): input arrives in the
runner's 80 ms chunks (shorter at the end of each turn); every complete 1920-sample frame is encoded and stepped as soon as it
is there, and the output is a FIFO that starts with one frame of zeros. Steps that return no tokens (the first two, the
model's delay) give a frame of zeros, so the output is continuous: the audio of the step that consumed input frame s plays
in [(s + 1) x 80 ms, (s + 2) x 80 ms), i.e. as soon as that input frame has arrived, as on the Moshi server; the one-frame lead
keeps partial chunks at turn ends from ever starving the queue (counted as `starved_samples`, expected 0).

Per conversation one line is appended to config["text_log"] (jsonl): scenario id (set by dmpe_run.py), steps, the text
tokens that are not PAD / EPAD as [step, id, piece], starved samples, wall seconds. Readings only; nothing changes behaviour.
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

CURRENT = [None]          # scenario id, set by dmpe_run.py just before the runner calls factory()


class _Shared:
    def __init__(self, config: dict):
        from moshi.models import LMGen, loaders
        self.device = config.get("device", "cuda")
        lora_dir = config.get("lora_dir")
        lw = str(Path(lora_dir) / "lora.safetensors") if lora_dir else None
        cp = str(Path(lora_dir) / "config.json") if lora_dir else None
        t0 = time.time()
        ckpt = loaders.CheckpointInfo.from_hf_repo(config.get("hf_repo", "kyutai/moshiko-pytorch-bf16"), config_path=cp, lora_weights=lw)
        self.mimi = ckpt.get_mimi(device=self.device)
        self.tok = ckpt.get_text_tokenizer()
        self.lm = ckpt.get_moshi(device=self.device, dtype=torch.bfloat16, fuse_lora=lw is not None)
        self.lm_gen = LMGen(self.lm, **ckpt.lm_gen_config)
        self.sr = int(self.mimi.sample_rate)
        self.frame = int(self.sr / self.mimi.frame_rate)
        self.mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)
        with torch.no_grad():
            for _ in range(4):
                codes = self.mimi.encode(torch.zeros(1, 1, self.frame, device=self.device))
                for c in range(codes.shape[-1]):
                    tk = self.lm_gen.step(codes[:, :, c:c + 1])
                    if tk is not None:
                        self.mimi.decode(tk[:, 1:])
        torch.cuda.synchronize()
        self.text_log = config.get("text_log")
        print(f"[dmpe-moshi] loaded {config.get('hf_repo', 'kyutai/moshiko-pytorch-bf16')} "
              f"{'+ LoRA ' + lw if lw else '(base)'} in {time.time() - t0:.1f}s; sr {self.sr}, frame {self.frame}; "
              f"lm_gen {ckpt.lm_gen_config}", flush=True)


class MoshiStream:
    def __init__(self, sh: _Shared):
        self.sh = sh
        self.sr = self.out_sr = sh.sr
        self.sid = CURRENT[0]
        sh.mimi.reset_streaming()
        sh.lm_gen.reset_streaming()
        self.skip = 1
        self.inbuf = np.zeros(0, np.float32)
        self.q = deque([np.zeros(sh.frame, np.float32)])
        self.qn = sh.frame
        self.steps = 0
        self.text = []
        self.starved = 0
        self.t0 = time.time()

    def _step_frame(self, fr: np.ndarray):
        sh = self.sh
        codes = sh.mimi.encode(torch.from_numpy(fr).to(sh.device)[None, None])
        if self.skip:                                   # server.py convention
            sh.mimi.reset_streaming()
            self.skip -= 1
        for c in range(codes.shape[-1]):
            tk = sh.lm_gen.step(codes[:, :, c:c + 1])
            if tk is None:
                out = np.zeros(sh.frame, np.float32)
            else:
                out = sh.mimi.decode(tk[:, 1:]).float().cpu().numpy()[0, 0].astype(np.float32)
                tid = int(tk[0, 0, 0].item())
                if tid not in (0, 3):
                    self.text.append([self.steps, tid, sh.tok.id_to_piece(tid)])
            self.q.append(out)
            self.qn += len(out)
            self.steps += 1

    def feed(self, audio) -> np.ndarray:
        x = np.asarray(audio, np.float32).reshape(-1)
        n = len(x)
        self.inbuf = np.concatenate([self.inbuf, x]) if len(self.inbuf) else x
        f = self.sh.frame
        with torch.no_grad():
            while len(self.inbuf) >= f:
                fr, self.inbuf = self.inbuf[:f], self.inbuf[f:]
                self._step_frame(np.ascontiguousarray(fr))
        parts, need = [], n
        while need > 0 and self.q:
            a = self.q[0]
            if len(a) <= need:
                parts.append(a)
                self.q.popleft()
                need -= len(a)
                self.qn -= len(a)
            else:
                parts.append(a[:need])
                self.q[0] = a[need:]
                self.qn -= need
                need = 0
        if need > 0:
            self.starved += need
            parts.append(np.zeros(need, np.float32))
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def close(self):
        if self.sh.text_log:
            rec = {"scenario_id": self.sid, "steps": self.steps, "text": self.text, "starved_samples": int(self.starved),
                   "wall_s": round(time.time() - self.t0, 1)}
            with open(self.sh.text_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def factory(config):
    sh = _Shared(config or {})
    return lambda: MoshiStream(sh)
