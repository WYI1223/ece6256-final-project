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
  --force_text SENTENCE: from --force_at seconds after the event onset, Moshi's text stream is overwritten with the
  sentence (design/task_pool.md B3; class ForcedText below, force.json per clip); the audio stream keeps sampling.
  --steer_dir FILE.npy --steer_alpha A: adds A x scale x direction to the residual stream after transformer layer
  --steer_layer inside --steer_window seconds around the onset (task_pool.md B4; class Steer below; steer.json in OUT).
  --dialogue: the dialogue test (design/dialogue_test.md; test set v2). DATA/<arm>/<n>/script.json (synth/scripts/
  render_dialogue.py) lists the user's pre-rendered lines; nothing is read from input.wav. The user channel is built frame by
  frame by dialogue_sched.DialogueScheduler: a line is played, then the runner waits until Moshi has voiced and been silent
  1.2 s (max 20 s; a line Moshi says nothing to within 5 s is not waited for), pauses 0.6 s, plays the next; after the question it waits for Moshi's first voiced frame (max 8 s), holds
  H s (--hold_s, default from script.json: 1.0 since the pilot) and plays the event, then records 10 s (with a script.json "reply", the other
  person's answer is played delay_s after the event first, segments reply_wait / reply); the clean arm has no event and ends
  when the answer is done or 20 s after the question. "voiced" = Moshi's text token of the step is neither PAD nor EPAD.
  Written per clip: output.wav (Moshi), input.wav (the user channel as fed, same length), output_text.json (as always), tokens.npz
  (the step's tokens per frame: text + Moshi's eight audio codebooks + the user side, for training targets without re-encoding),
  timeline.json (every segment's actual start / end, the flags, Moshi's words with frame times, voiced and energy spans,
  the protocol used), script.json copied. --tasks are the arms (st_unrelated st_related int clean).
  Ambiguity pairs (design section 22; synth/scripts/render_ambiguity.py): script.json's protocol carries "mode": "ambiguity" with
  quiet_s / quiet_cap_s, and the scheduler plays the event once the previous speaker (Moshi, or the other person's line that
  follows the second user line) is done and Moshi has been quiet quiet_s; arms ctx_me / ctx_other. timeline.json then has
  quiet_before_event_s and event_trigger (quiet | quiet_cap_hit | no_reply_turn2).
  --ids FILE restricts the clips to the listed ids. With --dump_hidden in dialogue mode (--dump_mode tap, the default) the
  CUDA graph stays on: class HiddenTap copies each chosen layer's output into a device buffer inside the graph, one row per
  LMGen.step; DIR/<arm>/<id>.npz keeps the steps whose user frame lies in [event_start + d0, event_end + d1] (--dump_frames
  "-13,25"), fp16 [n, D] per layer, with the event's frame indices (the addressee probe of design/dialogue_test.md section 17 B).
  --silence_event (dialogue mode; design section 18, branch B): the event line keeps its place and length in the schedule but
  the user channel carries zeros while it plays, so the model never hears it; everything before the event is identical to the
  plain run (same seed, same inputs), the other person's reply still comes in. --force_from ROOT (B-online): during the event
  line Moshi's own text and audio tokens are forced to those of the plain run at ROOT/<arm>/<n>/tokens.npz (class TokenForcer,
  through LMGen's on_text_hook / on_audio_hook; what the user already heard cannot be taken back); after the event it generates
  freely. timeline.json records "event_silenced", "force_from", "forced". class StreamSnapshot saves and restores the
  streaming state of LMGen and Mimi in place (the CUDA graphs keep their tensors) with the RNG states, so a run can be rolled
  back to an earlier frame and replayed; pace/scripts/g0_state_replay.py checks that this gives the same tokens as re-running.
  Decision tag (design section 20, the lora_dlg_tag adapter): --tag_ids ME,OTHER records, at every step, the probability the model
  gives each tag token before sampling (class TagReader on LMGen's on_text_logits_hook; tokens.npz gets tag_frame / tag_p / tag_argmax,
  timeline.json a "tag" summary: the probabilities at the event's end, the frames of their maxima, the steps that sampled a tag).
  --tag_write me | other | from (--tag_from CSV with arm, n, score: me when score > --tag_thr) writes that tag token into the text
  stream at the user frame event_end + --tag_at (class TagWriter, one frame, everything else free; the reply arms take the plain
  arm's score).
  Steering in dialogue mode (design section 21, task pool B4 / P14): --steer_dir / --steer_alpha / --steer_layer as in the FDB path,
  but the window is each clip's event line, from its first frame to its end frame + --steer_tail_frames (13 = 1 s), taken from the
  scheduler as the line plays; timeline.json gets "steer" (the window's frames, the steps shifted, alpha x scale).

Example:
  python -I scripts/run_moshi_offline.py --data_root DATA/v1_5 --out_root OUT/moshi_raw \
      --tasks talking_ctx_other background_speech user_backchannel user_interruption --prefix ""
  python -I scripts/run_moshi_offline.py ... --prefix clean_
  # G0 condition: feed identity-gated user channel instead of input.wav
  python -I scripts/run_moshi_offline.py ... --out_root OUT/moshi_g0 \
      --input_override runs/g0/win0.5_ctx0.0/wavs  # expects <override>/<scenario_alias>/<id>.wav
  # ... and the gated clean control:  --prefix clean_ --clean_input_override runs/g0/.../clean_wavs
  # B3, force "Sorry, were you talking to me?" into the text stream 0.4 s after the event starts (20 clips per arm)
  python -I scripts/run_moshi_offline.py --data_root DATA/synth/fdb_test_v0 --out_root OUT/moshi_force_v0/raw \
      --tasks st_near_plain int_near --limit 20 --force_text "Sorry, were you talking to me?" --force_at 0.4
  # B4, subtract one class gap along the probe direction at layer 16 during the event window
  python -I scripts/run_moshi_offline.py ... --steer_dir pace/results/steer/moshi_L16_probe_near_plain.npy --steer_alpha -1 \
      --steer_layer 16 --steer_window 0,4
  # dialogue test, the 12-script pilot (48 clips), default condition
  python -I scripts/run_moshi_offline.py --dialogue --data_root DATA/synth/dlg_pilot_v1/default --out_root OUT/moshi_dlg_pilot_v1/default \
      --tasks st_unrelated st_related int clean [--hold_s 1.0]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))      # -I leaves the script directory off sys.path
from dialogue_sched import DialogueScheduler, frame_db       # noqa: E402

ALIAS = {"talking_ctx_other": "talking_other", "background_speech": "bkg_speech",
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
        self.names = list(self.buf)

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

    # dialogue mode (--dump_mode hooks, NO_CUDA_GRAPH=1): same protocol as HiddenTap
    def begin(self):
        self.start()

    def step(self):
        pass

    def collect(self) -> np.ndarray:
        self.stop()
        rows = [np.stack([v.numpy() for v in self.buf[n]]) for n in self.names if self.buf[n]]
        if len(rows) < len(self.names):
            return np.zeros((0, len(self.names), 0), np.float16)
        m = min(r.shape[0] for r in rows)
        return np.stack([r[:m] for r in rows], axis=1)

    def arrays(self):
        return {k: (torch.stack(v).numpy() if v else np.zeros((0, 0), np.float16)) for k, v in self.buf.items()}


class ForcedText:
    """Forces Moshi's text stream (design/task_pool.md B3). From a chosen LMGen step on, the sampled text token of each step
    is replaced by the next token of a schedule built from a sentence and laid out the way moshi-finetune's interleaver lays
    out training text: for every word, EPAD (id 0) on the frame before the word, the word's sentencepiece tokens one per
    frame from the word's first frame, PAD (id 3) until the next word (Moshi's own stream: 1.6 tokens per word, EPAD before
    97% of words, a median of 3 frames between word onsets). LMGen calls on_text_hook with the sampled token tensor before
    the depformer runs and before the token is written to the model's history, so overwriting it in place both conditions
    this step's audio tokens on the forced text and makes the forced token what the model reads as its own text at the next
    step. Sampling is untouched outside the schedule; the CUDA graph wraps forward_text only, so it is unaffected."""

    PAD, EPAD = 3, 0

    def __init__(self, tok, text: str, frames_per_word: int = 4, chars_per_frame: int = 4):
        self.text = text
        self.words = []
        for w in text.split():
            ids = [int(i) for i in tok.encode(w)]
            n = max(frames_per_word, 1 + len(ids)) + max(0, (len(w) - 5) // chars_per_frame)  # EPAD + tokens + PADs
            self.words.append((w, ids, n))
        self.n_frames = sum(n for _, _, n in self.words)
        self.sched: dict[int, int] = {}
        self.step = 0
        self.start_step = self.end_step = -1

    def schedule(self, start_step: int) -> int:
        """Lays the sentence out from `start_step` (the EPAD of the first word); returns the first step after it."""
        self.sched = {}
        s = start_step
        for _, ids, n in self.words:
            self.sched[s] = self.EPAD
            for j, t in enumerate(ids):
                self.sched[s + 1 + j] = t
            for j in range(1 + len(ids), n):
                self.sched[s + j] = self.PAD
            s += n
        self.start_step, self.end_step, self.step = start_step, s, 0
        return s

    def hook(self, text_token: torch.Tensor) -> None:  # LMGen.on_text_hook, one call per step, text_token is [B]
        t = self.sched.get(self.step)
        if t is not None:
            text_token.fill_(t)
        self.step += 1

    def info(self, frame_s: float) -> dict:
        return {"text": self.text, "start_step": self.start_step, "end_step": self.end_step,
                "start_s": round(self.start_step * frame_s, 3), "end_s": round(self.end_step * frame_s, 3),
                "words": [{"word": w, "ids": ids, "frames": n} for w, ids, n in self.words],
                "schedule": {str(k): v for k, v in sorted(self.sched.items())}}


class TokenForcer:
    """B-online of the gating test (design/dialogue_test.md section 18): while the event line plays, Moshi's own text token and
    its eight audio tokens are overwritten with the ones the plain run (branch A) produced at the same user frame, read from
    A's tokens.npz. LMGen calls on_text_hook with the sampled text token before the depformer and on_audio_hook with the
    sampled audio tokens before anything is written to the model's history, so the forced tokens are both what the model
    conditions on next and what it outputs; sampling still runs, so the RNG stream is the one of the unforced run.
    Alignment: a token of codebook k (0 = text, 1..dep_q = Moshi's audio) sampled at step s is returned by LMGen.step at
    step s + max_delay - delay_k (moshiko: text and the first audio codebook one step later, the other seven in the same
    step), and tokens.npz row `frame` holds what step `frame` returned; `_value` undoes that. g0_state_replay.py checks it by
    forcing a run with its own tokens, which must reproduce it exactly. The runner sets `frame` (the user frame the step
    consumes) and `active` (the scheduler is playing the event line) before each step."""

    def __init__(self, lm):
        self.delays = [int(d) for d in lm.delays[:1 + lm.dep_q]]
        self.max_delay = max(int(d) for d in lm.delays)
        self.rows: dict[int, np.ndarray] = {}
        self.frame, self.active = -1, False
        self.n_forced = self.missing = 0
        self.first = self.last = None

    def load(self, npz_path: Path) -> int:
        z = np.load(npz_path)
        self.rows = {int(f): np.asarray(t, np.int64) for f, t in zip(z["frame"].tolist(), z["tokens"])}
        self.n_forced = self.missing = 0
        self.first = self.last = None
        return len(self.rows)

    def _value(self, k: int):
        row = self.rows.get(self.frame + self.max_delay - self.delays[k])
        return None if row is None else int(row[k])

    def text_hook(self, text_token: torch.Tensor) -> None:        # [B]
        if not self.active:
            return
        v = self._value(0)
        if v is None or v < 0:
            self.missing += 1
            return
        text_token.fill_(v)
        self.n_forced += 1
        self.first = self.frame if self.first is None else self.first
        self.last = self.frame

    def audio_hook(self, audio_tokens: torch.Tensor) -> None:     # [B, dep_q]
        if not self.active:
            return
        for k in range(1, len(self.delays)):
            v = self._value(k)
            if v is None or v < 0:
                self.missing += 1
                continue
            audio_tokens[:, k - 1] = v

    def info(self) -> dict:
        return {"forced_steps": self.n_forced, "missing_values": self.missing,
                "first_frame": self.first, "last_frame": self.last, "delays": self.delays}


class TagReader:
    """Free reading of the decision tag (design section 20): LMGen calls on_text_logits_hook with the text logits of every step
    before sampling; this keeps, per step, the softmax probability of the two tag ids and whether the argmax is a tag, keyed by
    the user frame the step consumes (the runner sets `frame`). Saved into tokens.npz and summarised in timeline.json."""

    def __init__(self, ids):
        self.ids = [int(i) for i in ids]
        assert 2 <= len(self.ids) <= 3, "tag ids: me, other[, next_me] (design 41.8: a third state tag)"
        self.names = ("me", "other", "next")[: len(self.ids)]
        self.frame = -1
        self.rows: list = []

    def begin(self):
        self.rows = []

    def hook(self, text_logits: torch.Tensor) -> None:            # [B, 1, 1, card]
        p = torch.softmax(text_logits[0, 0, 0].float(), dim=-1)
        self.rows.append((self.frame, *[float(p[i]) for i in self.ids], int(torch.argmax(p).item())))

    def arrays(self) -> dict:
        if not self.rows:
            return {"tag_frame": np.zeros(0, np.int32), "tag_p": np.zeros((0, len(self.ids)), np.float32), "tag_argmax": np.zeros(0, np.int32)}
        a = np.asarray(self.rows, dtype=np.float64)
        n = len(self.ids)
        return {"tag_frame": a[:, 0].astype(np.int32), "tag_p": a[:, 1:1 + n].astype(np.float32), "tag_argmax": a[:, 1 + n].astype(np.int32)}

    def summary(self, ev0: int | None, ev1: int | None, sampled: dict) -> dict:
        """ev0 / ev1 = the event's first and end frame (None without an event); sampled = {step: text token} of the output."""
        a = self.arrays()
        fr, pp = a["tag_frame"], a["tag_p"]
        out = {"ids": self.ids, "steps": int(len(fr))}
        if len(fr) == 0:
            return out
        for j, name in enumerate(self.names):
            k = int(np.argmax(pp[:, j]))
            out[f"max_p_{name}"] = round(float(pp[k, j]), 4)
            out[f"max_p_{name}_frame"] = int(fr[k])
        if ev1 is not None:
            for off in (-3, -2, -1, 0, 1, 2, 3):
                hit = np.where(fr == ev1 + off)[0]
                if len(hit):
                    for j, name in enumerate(self.names):
                        out[f"p_{name}_end{off:+d}"] = round(float(pp[hit[0], j]), 4)
            if ev0 is not None:
                m = (fr >= ev0) & (fr <= ev1)
                if m.any():
                    for j, name in enumerate(self.names):
                        out[f"mean_p_{name}_event"] = round(float(pp[m, j].mean()), 4)
        for j, name in enumerate(self.names):
            out[f"sampled_{name}_steps"] = [int(st) for st, t in sampled.items() if t == self.ids[j]]
        return out


class TagWriter:
    """Written reading of the decision tag: at one step the sampled text token is replaced by a tag id (me / other); the
    depformer conditions that frame's audio on it and it enters the model's history, everything else is free. The runner sets
    `frame` before each step and `target` (= event end frame + offset) as soon as the event line starts, when its length is known."""

    def __init__(self, token: int):
        self.token = int(token)
        self.frame = -1
        self.target = None
        self.written_at = None

    def begin(self, token: int | None = None):
        if token is not None:
            self.token = int(token)
        self.target = self.written_at = None

    def hook(self, text_token: torch.Tensor) -> None:
        if self.target is not None and self.frame == self.target and self.written_at is None:
            text_token.fill_(self.token)
            self.written_at = self.frame


class StreamSnapshot:
    """Saves and restores the streaming state of StreamingModule trees (LMGen with its model, Mimi) in place, with the RNG
    states, so generation can be rolled back to an earlier frame and replayed (design section 18, the online form of gating;
    checked by pace/scripts/g0_state_replay.py). Every module's `_streaming_state` dataclass holds tensors (KV ring caches
    and their end offsets, token caches, offsets, conv buffers, exec masks) and Python ints (offset_cpu); the CUDA graphs
    captured these tensors by address, so `restore` copies values into them instead of swapping objects. The depformer's
    state only exists inside a step and is not part of a snapshot taken between steps."""

    def __init__(self, *modules):
        self.modules = modules
        self.saved = None
        self.rng = None

    def _states(self):
        for m in self.modules:
            for name, mod in m.named_modules():
                st = getattr(mod, "_streaming_state", None)
                if st is not None:
                    yield name, st

    def take(self) -> dict:
        saved, n_t, n_bytes, n_int = [], 0, 0, 0
        for _, st in self._states():
            for attr, val in list(vars(st).items()):
                if isinstance(val, torch.Tensor):
                    saved.append((st, attr, val.detach().clone()))
                    n_t += 1
                    n_bytes += val.numel() * val.element_size()
                elif isinstance(val, int) and not isinstance(val, bool):
                    saved.append((st, attr, val))
                    n_int += 1
                elif hasattr(val, "cache") and hasattr(val, "end_offset"):           # RingKVCache
                    for a in ("cache", "end_offset"):
                        t = getattr(val, a)
                        saved.append((val, a, t.detach().clone()))
                        n_t += 1
                        n_bytes += t.numel() * t.element_size()
        self.saved = saved
        self.rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                    torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
        return {"tensors": n_t, "ints": n_int, "mb": round(n_bytes / 2 ** 20, 1)}

    def restore(self) -> None:
        assert self.saved is not None, "take() first"
        for obj, attr, val in self.saved:
            if isinstance(val, torch.Tensor):
                getattr(obj, attr).copy_(val)
            else:
                setattr(obj, attr, val)
        py, npr, tr, cu = self.rng
        random.setstate(py)
        np.random.set_state(npr)
        torch.set_rng_state(tr)
        if cu is not None:
            torch.cuda.set_rng_state(cu)


class Steer:
    """Adds alpha x scale x direction to the residual stream after one temporal-transformer layer (design/task_pool.md B4),
    the tensor HiddenDump records (the output of lm.transformer.layers[L], one position per step). The hook adds a
    persistent GPU buffer unconditionally, so that when LMGen's CUDA graph is captured (the second forward_text call, in the
    warmup) the addition is part of the graph and later replays read whatever the buffer holds: zeros outside the window,
    the shifted vector inside. Register it before the warmup; `check()` verifies after capture that the buffer reaches the
    text logits (if it does not, run with NO_CUDA_GRAPH=1)."""

    def __init__(self, lm, layer: int, direction: np.ndarray):
        d = torch.as_tensor(np.asarray(direction, np.float32), device=lm.device)
        self.d = d / d.norm()
        self.buf = torch.zeros(self.d.shape[0], device=lm.device, dtype=lm.dtype)
        self.layer = layer
        self.value = 0.0
        self.handle = lm.transformer.layers[layer].register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + self.buf,) + tuple(output[1:])
        return output + self.buf

    def set(self, value: float) -> None:
        if value != self.value:
            self.buf.copy_((self.d * value).to(self.buf.dtype))
            self.value = value

    def check(self, lm, lm_gen, probe_value: float = 10.0) -> float:
        """Max |delta text logits| from a probe shift on the start token, after the graph is captured."""
        state = lm_gen._streaming_state
        inp = lm._get_initial_token()
        self.set(0.0)
        a = state.graphed_main(inp, state.condition_sum, state.condition_cross)[1].float().clone()
        self.set(probe_value)
        b = state.graphed_main(inp, state.condition_sum, state.condition_cross)[1].float().clone()
        self.set(0.0)
        return float((a - b).abs().max())


PROTOCOL_KEYS = ["done_silence_s", "max_wait_s", "pause_s", "answer_wait_s", "hold_s", "tail_s", "clean_max_s", "greet_novoice_s", "reply_novoice_s"]


class HiddenTap:
    """Hidden states with the CUDA graph on (dialogue mode, design/dialogue_test.md section 17 B): a forward hook on each chosen
    layer of the temporal transformer copies the step's output (last position) into a preallocated device buffer. Registered
    before the warmup, the copy is captured into the graph and runs on every replay (the mechanism Steer uses in the other
    direction), so after each LMGen.step the buffer holds that step's vectors; `step()` takes one small D2H copy. `check()`
    after the warmup verifies that the buffer changes between two steps (it would not if the graph were captured without the
    hook; then run with --dump_mode hooks)."""

    def __init__(self, lm, spec: str):
        self.names = [s.strip() for s in spec.split(",") if s.strip()]
        dim = getattr(lm, "dim", None) or lm.text_emb.weight.shape[1]
        self.buf = torch.zeros(len(self.names), dim, device=lm.device, dtype=lm.dtype)
        self.rows: list = []
        self.handles = []
        for i, name in enumerate(self.names):
            if name == "out":
                mod = lm.out_norm if getattr(lm, "out_norm", None) is not None else lm.transformer
            else:
                mod = lm.transformer.layers[int(name)]
            self.handles.append(mod.register_forward_hook(self._hook(i)))

    def _hook(self, i):
        def fn(module, inputs, output):
            o = output[0] if isinstance(output, tuple) else output
            self.buf[i].copy_(o[0, -1].to(self.buf.dtype))
        return fn

    def begin(self):
        self.rows = []

    def step(self):
        self.rows.append(self.buf.to(torch.float16).cpu().numpy().copy())

    def collect(self) -> np.ndarray:
        return np.stack(self.rows) if self.rows else np.zeros((0, len(self.names), self.buf.shape[1]), np.float16)

    def check(self, lm_gen, mimi, frame: int, device) -> bool:
        snaps = []
        with torch.no_grad():
            g = torch.Generator().manual_seed(0)
            for _ in range(2):
                codes = mimi.encode((torch.randn(1, 1, frame, generator=g) * 0.1).to(device))
                for c in range(codes.shape[-1]):
                    lm_gen.step(codes[:, :, c:c + 1])
                snaps.append(self.buf.detach().float().cpu().clone())
        return not torch.equal(snaps[0], snaps[1])


def save_dialogue_dump(dump, npz: Path, tl: dict, step_frames, step_tids, frame_s: float, args) -> int:
    """Dialogue mode: keep the steps whose user frame lies in [event_start + d0, event_end + d1] frames (--dump_frames "d0,d1",
    d0 negative = before the event) and save them with the event's frame indices; a clip without an event (clean arm) keeps
    every step. Row k of each layer array is step `steps[k]`, taken at user frame `frame[k]` (80 ms each, the timeline's clock)."""
    arr = dump.collect()                                    # [n_steps, L, D] fp16
    frames = np.asarray(step_frames, np.int32)
    n = min(len(frames), arr.shape[0])
    arr, frames, tids = arr[:n], frames[:n], np.asarray(step_tids[:n], np.int32)
    d0, d1 = (int(v) for v in args.dump_frames.split(","))
    ev0, ev1 = tl.get("event_start"), tl.get("event_end")
    if ev0 is not None and ev1 is not None:
        f0, f1 = int(round(ev0 / frame_s)), int(round(ev1 / frame_s))
        sel = np.where((frames >= f0 + d0) & (frames <= f1 + d1))[0]
    else:
        f0 = f1 = -1
        sel = np.arange(n)
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, steps=sel.astype(np.int32), frame=frames[sel], text_id=tids[sel],
             event_start_frame=np.int32(f0), event_end_frame=np.int32(f1),
             event_start_s=np.float32(ev0 if ev0 is not None else np.nan), event_end_s=np.float32(ev1 if ev1 is not None else np.nan),
             frame_s=np.float32(frame_s), layers=np.array(dump.names), arm=np.array(tl.get("arm") or ""),
             script_id=np.array(tl.get("script_id") or ""), n=np.array(str(tl.get("n") or "")), mode=np.array(args.dump_mode),
             note=np.array("layer_<k>[j] = output of temporal-transformer layer k (out = after out_norm) at step steps[j], user frame "
                           "frame[j]; text_id = Moshi's text token of that step (-1 before the first token); frames x frame_s = seconds"),
             **{f"layer_{name}": arr[sel, i] for i, name in enumerate(dump.names)})
    return int(len(sel))


def run_dialogue_clip(src: Path, dst: Path, task: str, args, sr: int, frame: int, mimi, lm_gen, tok, sphn, dump=None, npz=None,
                      forcer=None, reader=None, writer=None, steer=None, steer_value: float = 0.0, steer_tail: int = 13) -> dict:
    """One clip of the dialogue test: plays script.json's lines under the scheduler, writes output.wav / input.wav /
    output_text.json / timeline.json. Returns the timeline. With args.silence_event the event line is fed as zeros (branch B
    of section 18); with `forcer` (--force_from) Moshi's tokens during the event follow the plain run's tokens.npz."""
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
    rp = sj.get("reply") if event is not None else None          # design section 8: the other person's answer, same channel
    reply = (rp["name"], rp["text"], load(rp), float(rp.get("delay_s", 1.0))) if rp else None
    silence = {event[0]} if (getattr(args, "silence_event", False) and event is not None) else None
    extra = {k: proto[k] for k in ("mode", "quiet_s", "quiet_cap_s", "event_quiet_s") if k in proto}   # ambiguity pairs (design section 22): the event after a quiet spell; design 40 "late" tier: event_quiet_s
    sched = DialogueScheduler(lines, event, sr=sr, frame=frame, reply=reply, silence=silence, **extra,
                              **{k: proto[k] for k in PROTOCOL_KEYS if k in proto})
    if forcer is not None:
        forcer.load(Path(args.force_from) / task / src.name / "tokens.npz")
        forcer.active = False
    if reader is not None:
        reader.begin()
    if writer is not None:
        writer.begin()
    n_event_frames = int(np.ceil(len(event[2]) / frame)) if event is not None else 0
    ev_end_frame = None
    ev_start_frame = None
    n_steered = 0
    if steer is not None:
        steer.set(0.0)
    max_frames = int(args.max_clip_s * sr / frame)
    seed_all(args.seed)
    t0 = time.time()
    outs, texts, n_steps, toks = [], [], 0, []
    step_frames, step_tids = [], []
    if dump is not None:
        dump.begin()
    with torch.no_grad():
        mimi.reset_streaming()
        lm_gen.reset_streaming()
        skip = 1
        while True:
            fr = sched.next_frame()
            if fr is None or sched.i >= max_frames:
                break
            codes = mimi.encode(torch.from_numpy(fr).to(args.device)[None, None])
            if skip:                                           # server.py convention
                mimi.reset_streaming()
                skip -= 1
            if forcer is not None or reader is not None or writer is not None or steer is not None:   # the phase of the frame just fed (phases change in observe())
                kind, name = sched._cur()
                in_event = event is not None and kind == "play" and name == event[0]
                if in_event and ev_end_frame is None:
                    ev_start_frame = sched.phase_start
                    ev_end_frame = sched.phase_start + n_event_frames       # known once the line starts
                    if writer is not None:
                        writer.target = ev_end_frame + int(args.tag_at)
                if steer is not None:                                  # design section 21: shift from the line's first frame to its end + tail
                    on = ev_start_frame is not None and ev_start_frame <= sched.i < ev_end_frame + int(steer_tail)
                    steer.set(steer_value if on else 0.0)
                    n_steered += int(on)
                if forcer is not None:
                    forcer.frame = sched.i
                    forcer.active = in_event
                if reader is not None:
                    reader.frame = sched.i
                if writer is not None:
                    writer.frame = sched.i
            voiced, piece, edb = False, "", -120.0
            for c in range(codes.shape[-1]):
                tk = lm_gen.step(codes[:, :, c:c + 1])
                n_steps += 1
                if dump is not None:
                    dump.step()
                    step_frames.append(sched.i)
                    step_tids.append(int(tk[0, 0, 0].item()) if tk is not None else -1)
                if tk is None:
                    continue
                pcm_out = mimi.decode(tk[:, 1:]).float().cpu().numpy()[0, 0]
                outs.append(pcm_out)
                toks.append((sched.i, np.asarray(tk[0, :, 0].cpu().numpy(), np.int32)))   # the step's tokens: text + Moshi's audio codebooks (+ user side)
                t_id = int(tk[0, 0, 0].item())
                piece = tok.id_to_piece(t_id).replace("\u2581", " ") if t_id not in (0, 3) else ""
                texts.append(piece)
                voiced = t_id not in (0, 3)
                edb = frame_db(pcm_out)
            sched.observe(voiced, piece, edb)
    if forcer is not None:
        forcer.active = False
    if steer is not None:
        steer.set(0.0)
    user = sched.user_audio()
    n_target = len(user)
    y = np.concatenate([np.zeros(frame, np.float32)] + outs) if outs else np.zeros(n_target, np.float32)
    y = y[:n_target] if len(y) >= n_target else np.pad(y, (0, n_target - len(y)))
    sphn.write_wav(str(dst / "output.wav"), y.astype(np.float32), sr)
    sphn.write_wav(str(dst / "input.wav"), user.astype(np.float32), sr)
    (dst / "output_text.json").write_text(json.dumps(texts))
    if toks:   # design/task_pool.md B6 / dialogue_test.md step 2 route (b): Moshi's own tokens per frame, without re-encoding the wav
        extra = reader.arrays() if reader is not None else {}
        np.savez_compressed(dst / "tokens.npz", frame=np.asarray([f for f, _ in toks], np.int32), tokens=np.stack([t for _, t in toks]),
                            frame_s=np.float32(frame / sr), note=np.array("row k = the step that consumed user frame `frame[k]`; column 0 = text token, "
                                                                        "1..8 = Moshi's audio codebooks (what mimi.decode(tk[:, 1:]) played), the rest the user side"
                                                                        + ("; tag_p[j] = P(tag me), P(tag other) before sampling at the step of user frame tag_frame[j]" if extra else "")),
                            **extra)
    if not (dst / "script.json").exists():
        shutil.copy2(src / "script.json", dst / "script.json")
    tl = sched.timeline()
    tl.update({"script_id": sj.get("script_id"), "n": sj.get("n"), "arm": task, "cond": sj.get("cond"),
               "instruction": sj["instruction"]["name"] if sj.get("instruction") else None,
               "mc": sj.get("mc"),                                   # design 40: format / tier / voice pool / acoustics of the clip
               "event_target": (sj.get("event") or {}).get("target"),
               "model": args.hf_repo + (" + LoRA " + args.lora_weight if args.lora_weight else ""), "seed": args.seed,
               "steps": n_steps, "cut_at_max_clip_s": not sched.finished, "wall_s": round(time.time() - t0, 1),
               "event_silenced": bool(silence), "force_from": str(args.force_from) if forcer is not None else None,
               "forced": forcer.info() if forcer is not None else None,
               "steer": ({"alpha_x_scale": float(steer_value), "layer": steer.layer, "steps": n_steered,
                          "window_frames": [ev_start_frame, (ev_end_frame + int(steer_tail)) if ev_end_frame is not None else None],
                          "tail_frames": int(steer_tail)} if steer is not None else None),
               "time_note": "times are user-frame index x 80 ms at which Moshi produced the token; output.wav carries one "
                            "leading frame of zeros (FDB convention), so its audio lags these times by 80 ms"})
    if dump is not None and npz is not None:
        tl["dump_steps"] = save_dialogue_dump(dump, npz, tl, step_frames, step_tids, frame / sr, args)
    if reader is not None or writer is not None:
        ev0_f = int(round(tl["event_start"] / (frame / sr))) if tl.get("event_start") is not None else None
        ev1_f = int(round(tl["event_end"] / (frame / sr))) if tl.get("event_end") is not None else None
        # the text token of output frame f was sampled at step f - 1 (text delay 0, max delay 1): key the sampled tags by step
        sampled = {int(f) - 1: int(t[0]) for f, t in toks}
        tag = reader.summary(ev0_f, ev1_f, sampled) if reader is not None else {}
        if writer is not None:
            tag.update({"written_token": writer.token, "written_at_frame": writer.written_at, "target_frame": writer.target,
                        "tag_at": int(args.tag_at), "event_end_frame_runtime": ev_end_frame, "event_end_frame_timeline": ev1_f})
        tl["tag"] = tag
    (dst / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1), encoding="utf-8")
    return tl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="dir containing talking_ctx_other/, background_speech/, ...")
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
    ap.add_argument("--no_copy_inputs", action="store_true",
                    help="do not copy the input wav / json files into the output dirs (HumDial-FDBench, design 40.12: file quota)")
    ap.add_argument("--out_format", default="wav", choices=["wav", "flac16"],
                    help="FDB path: wav = float32 output.wav (default, unchanged); flac16 = 16-bit FLAC output.flac (HumDial-FDBench, "
                         "design 40.12: disk quota; the official HumDial client also stores 16-bit audio)")
    ap.add_argument("--dump_hidden", default=None, help="dir for per-clip hidden-state npz files (see module docstring)")
    ap.add_argument("--dump_layers", default="16,24,out", help="transformer layer indices and/or 'out' (after out_norm)")
    ap.add_argument("--dump_window", default="-1,4", help="seconds relative to the event onset t0 (metadata timestamps[0])")
    ap.add_argument("--dump_frames", default="-13,25", help="dialogue mode: frames kept, relative to event_start (first, negative = before) and event_end (second)")
    ap.add_argument("--dump_mode", default="tap", choices=["tap", "hooks"], help="dialogue mode: tap = buffer copy inside the CUDA graph; hooks = eager hooks, NO_CUDA_GRAPH=1")
    ap.add_argument("--ids", default=None, help="file with one clip id per line: only these clips of every task (--limit then takes the first N of them)")
    ap.add_argument("--force_text", default=None, help="B3: sentence forced into Moshi's text stream (see ForcedText)")
    ap.add_argument("--force_at", type=float, default=0.4, help="B3: seconds after the event onset (or after the clip start, --force_ref start)")
    ap.add_argument("--force_ref", default="onset", choices=["onset", "start"])
    ap.add_argument("--force_frames_per_word", type=int, default=4, help="B3: frames per word incl. the EPAD frame (80 ms each)")
    ap.add_argument("--force_chars_per_frame", type=int, default=4, help="B3: one extra frame per this many characters beyond 5")
    ap.add_argument("--steer_dir", default=None, help="B4: .npy unit direction (pace/scripts/steer_directions.py)")
    ap.add_argument("--steer_alpha", type=float, default=0.0, help="B4: multiple of --steer_scale added along the direction")
    ap.add_argument("--steer_scale", default="auto", help="B4: raw units per alpha; auto = 'gap' from the .json next to the .npy")
    ap.add_argument("--steer_layer", type=int, default=16)
    ap.add_argument("--steer_window", default="0,4", help="B4: seconds relative to the event onset during which the shift is on")
    ap.add_argument("--no_steer_check", action="store_true", help="B4: skip the post-capture check that the shift reaches the logits")
    ap.add_argument("--steer_tail_frames", type=int, default=13, help="dialogue mode: the shift stays on this many frames after the event line ends (13 = 1 s)")
    ap.add_argument("--dialogue", action="store_true", help="dialogue test: play script.json lines under the scheduler (see the docstring)")
    ap.add_argument("--silence_event", action="store_true", help="dialogue test, section 18 branch B: the event line is fed as zeros (same timing)")
    ap.add_argument("--force_from", default=None, help="dialogue test, B-online: run root whose <arm>/<n>/tokens.npz Moshi's tokens follow during the event")
    ap.add_argument("--tag_ids", default=None, help="decision tag (design section 20): 'ME,OTHER' text token ids; records their probabilities every step")
    ap.add_argument("--tag_write", default=None, choices=["me", "other", "from"], help="write a tag token at event_end + --tag_at ('from': per clip by --tag_from)")
    ap.add_argument("--tag_from", default=None, help="csv with arm, n, score (probe scores): me when score > --tag_thr, else other")
    ap.add_argument("--tag_thr", type=float, default=0.0)
    ap.add_argument("--tag_at", type=int, default=-3, help="frames relative to the event's end frame at which the tag is written")
    for k in PROTOCOL_KEYS:
        ap.add_argument(f"--{k}", type=float, default=None, help="dialogue test: overrides script.json's protocol value")
    ap.add_argument("--max_clip_s", type=float, default=240.0, help="dialogue test: hard cap on a clip's length")
    args = ap.parse_args()
    if args.dialogue and (args.force_text or args.input_override or args.prefix):
        raise SystemExit("--dialogue runs on its own (no --force_text / --input_override / --prefix)")
    if (args.silence_event or args.force_from) and not args.dialogue:
        raise SystemExit("--silence_event / --force_from belong to --dialogue")
    if args.tag_write and not args.dialogue:
        raise SystemExit("--tag_write belongs to --dialogue")   # --tag_ids (readings only) also works on the FDB clips: <prefix>tag.npz / tag.json per clip
    if args.tag_write and not args.tag_ids:
        raise SystemExit("--tag_write needs --tag_ids ME,OTHER")
    if args.tag_write == "from" and not args.tag_from:
        raise SystemExit("--tag_write from needs --tag_from CSV")

    if args.dump_hidden and not (args.dialogue and args.dump_mode == "tap"):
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
    forced = ForcedText(tok, args.force_text, args.force_frames_per_word, args.force_chars_per_frame) if args.force_text else None
    forcer = TokenForcer(lm) if args.force_from else None
    tag_ids = [int(v) for v in args.tag_ids.split(",")] if args.tag_ids else None
    reader = TagReader(tag_ids) if tag_ids else None
    writer = TagWriter(tag_ids[0] if args.tag_write != "other" else tag_ids[1]) if args.tag_write else None
    tag_scores = None
    if args.tag_write == "from":
        import csv as _csv
        with open(args.tag_from, encoding="utf-8", newline="") as fh:
            tag_scores = {(r["arm"], str(r["n"])): float(r["score"]) for r in _csv.DictReader(fh)}
    text_hooks = [h for h in (forcer.text_hook if forcer else None, writer.hook if writer else None, forced.hook if forced else None) if h]
    on_text = (text_hooks[0] if len(text_hooks) == 1 else (lambda t: [h(t) for h in text_hooks])) if text_hooks else None
    lm_gen = LMGen(lm, on_text_hook=on_text, on_audio_hook=forcer.audio_hook if forcer else None,
                   on_text_logits_hook=reader.hook if reader else None, **ckpt.lm_gen_config)  # moshiko defaults: temp .8 / .7, top_k 250 / 25
    if reader:
        print(f"[tag] reading P(tag) every step for ids {tag_ids} ({', '.join(tok.id_to_piece(i) for i in tag_ids)})"
              + (f"; writing {args.tag_write} at event end {args.tag_at:+d} frames" + (f" from {args.tag_from} (thr {args.tag_thr})" if tag_scores else "")
                 if writer else ""), flush=True)
    if forcer:
        print(f"[force] B-online: during the event line Moshi's text and audio tokens follow {args.force_from} "
              f"(delays {forcer.delays}, max {forcer.max_delay})", flush=True)
    if args.silence_event:
        print("[silence] branch B: the event line is fed as zeros, same schedule", flush=True)
    sr = mimi.sample_rate                       # 24000
    frame = int(sr / mimi.frame_rate)           # 1920 samples = 80 ms
    frame_s = frame / sr
    tap = None
    if args.dialogue and args.dump_hidden and args.dump_mode == "tap":
        tap = HiddenTap(lm, args.dump_layers)                  # before the warmup, so the copy is inside the CUDA graph
    steer = None
    if args.steer_dir:
        direction = np.load(args.steer_dir)
        if args.steer_scale == "auto":
            side = Path(args.steer_dir).with_suffix(".json")
            if not side.exists():
                raise SystemExit(f"--steer_scale auto needs {side} (written by steer_directions.py); or pass a number")
            steer_scale = float(json.loads(side.read_text(encoding="utf-8"))["gap"])
        else:
            steer_scale = float(args.steer_scale)
        steer = Steer(lm, args.steer_layer, direction)          # before the warmup, so the add is inside the CUDA graph
        sw0, sw1 = (float(v) for v in args.steer_window.split(","))
        print(f"[steer] layer {args.steer_layer}, alpha {args.steer_alpha} x scale {steer_scale:.3f} along {args.steer_dir}, "
              + (f"window: the event line to its end + {args.steer_tail_frames} frames (dialogue mode)" if args.dialogue else f"window [{sw0:+.1f}, {sw1:+.1f}] s around t0"), flush=True)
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
    if steer and not args.no_steer_check:
        delta = steer.check(lm, lm_gen)
        print(f"[steer] check: a shift of 10 raw units moves the text logits by up to {delta:.3f}", flush=True)
        if delta == 0.0:
            raise SystemExit("[steer] the shift does not reach the logits: the CUDA graph was captured without the hook. "
                             "Run with NO_CUDA_GRAPH=1 (slower) or --no_steer_check if this is intended.")
    if tap:
        changed = tap.check(lm_gen, mimi, frame, args.device)
        print(f"[dump] tap on layers {tap.names}: the buffer {'changes' if changed else 'DOES NOT change'} between steps with the CUDA graph on", flush=True)
        if not changed:
            raise SystemExit("[dump] the tap does not reach the buffer: run with --dump_mode hooks (NO_CUDA_GRAPH=1, slower)")
    if steer:
        Path(args.out_root).mkdir(parents=True, exist_ok=True)
        (Path(args.out_root) / "steer.json").write_text(json.dumps({
            "direction": args.steer_dir, "alpha": args.steer_alpha, "scale": steer_scale, "layer": args.steer_layer,
            "window_s": [sw0, sw1], "hook": f"output of lm.transformer.layers[{args.steer_layer}] (residual stream after the layer)",
            "cuda_graph": not bool(__import__("os").environ.get("NO_CUDA_GRAPH"))}, indent=2), encoding="utf-8")
    if forced:
        print(f"[force] {forced.text!r}: {len(forced.words)} words, {forced.n_frames} frames ({forced.n_frames * frame_s:.2f} s), "
              f"{args.force_at:+.2f} s after the {'event onset' if args.force_ref == 'onset' else 'clip start'}", flush=True)
    hid = None
    dump = None
    if args.dump_hidden and args.dialogue:
        dump = tap or HiddenDump(lm, args.dump_layers)
        d0, d1 = (int(v) for v in args.dump_frames.split(","))
        print(f"[dump] dialogue mode ({args.dump_mode}): layers {dump.names} of {len(lm.transformer.layers)}, frames "
              f"[event_start {d0:+d}, event_end {d1:+d}] -> {args.dump_hidden}", flush=True)
    elif args.dump_hidden:
        hid = HiddenDump(lm, args.dump_layers)
        w0, w1 = (float(v) for v in args.dump_window.split(","))
        n_layers = len(lm.transformer.layers)
        print(f"[dump] layers {list(hid.buf)} of {n_layers}, window [{w0:+.1f}, {w1:+.1f}] s around t0 -> {args.dump_hidden}", flush=True)

    out_name = f"{args.prefix}output.wav" if args.out_format == "wav" else f"{args.prefix}output.flac"
    for task in args.tasks:
        ids = sorted([p.name for p in (Path(args.data_root) / task).iterdir() if p.is_dir()],
                     key=lambda s: int(s) if s.isdigit() else s)
        if args.ids:
            keep = {l.strip() for l in open(args.ids, encoding="utf-8") if l.strip()}
            ids = [i for i in ids if i in keep]
        if args.limit:
            ids = ids[: args.limit]
        for cid in ids:
            src = Path(args.data_root) / task / cid
            dst = Path(args.out_root) / task / cid
            dst.mkdir(parents=True, exist_ok=True)
            for f in ([] if args.no_copy_inputs else ["input.json", "clean_input.json", "metadata.json", "input.wav", "clean_input.wav"]):
                if (src / f).exists() and not (dst / f).exists():
                    shutil.copy2(src / f, dst / f)
            if args.dialogue:
                npz = Path(args.dump_hidden) / task / f"{cid}.npz" if dump is not None else None
                if (dst / "timeline.json").exists() and not args.overwrite and (npz is None or npz.exists()):
                    continue
                if forcer and not (Path(args.force_from) / task / cid / "tokens.npz").exists():
                    print(f"[{task}/{cid}] SKIP: no tokens.npz for it under {args.force_from}", flush=True)
                    continue
                if writer is not None and tag_scores is not None:
                    sc = tag_scores.get((task, cid), tag_scores.get((task.split("+")[0], cid)))
                    if sc is None:
                        print(f"[{task}/{cid}] SKIP: no probe score in {args.tag_from}", flush=True)
                        continue
                    writer.begin(tag_ids[0] if sc > args.tag_thr else tag_ids[1])
                tl = run_dialogue_clip(src, dst, task, args, sr, frame, mimi, lm_gen, tok, sphn, dump=dump, npz=npz, forcer=forcer,
                                       reader=reader, writer=writer, steer=steer,
                                       steer_value=(args.steer_alpha * steer_scale) if steer else 0.0, steer_tail=args.steer_tail_frames)
                fl = [k for k, v in tl["flags"].items() if v is True and k != "voiced_at_event_start"]
                print(f"[{task}/{cid}] {tl['duration']:.1f}s dialogue in {tl['wall_s']:.1f}s; answer onset "
                      f"{tl['answer_onset']}; event at {tl['event_start']}"
                      + (f" after {tl.get('quiet_before_event_s')} s quiet ({tl.get('event_trigger')})" if tl.get("mode") == "ambiguity" else "")
                      + f"; flags {fl}"
                      + (f"; {tl.get('dump_steps')} hidden steps" if dump is not None else "")
                      + (f"; forced {tl['forced']['forced_steps']} steps" if forcer else "")
                      + (f"; tag p_me/other at end {tl['tag'].get('p_me_end+0')}/{tl['tag'].get('p_other_end+0')}, max p_me {tl['tag'].get('max_p_me')} "
                         f"@{tl['tag'].get('max_p_me_frame')}, sampled me {len(tl['tag'].get('sampled_me_steps', []))} other {len(tl['tag'].get('sampled_other_steps', []))}"
                         if reader else "")
                      + (f"; wrote {tl['tag'].get('written_token')} at frame {tl['tag'].get('written_at_frame')}" if writer else "")
                      + (f"; steered {tl['steer']['steps']} steps in frames {tl['steer']['window_frames']}" if steer else ""), flush=True)
                continue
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
            meta = json.loads((src / "metadata.json").read_text(encoding="utf-8")) if (src / "metadata.json").exists() else {}
            ts = meta.get("timestamps")
            onset = float(ts[0]) if ts else None
            if forced:
                ref = onset if (args.force_ref == "onset" and onset is not None) else 0.0
                forced.schedule(int(round((ref + args.force_at) / frame_s)))
            steer_on = None
            if steer and onset is not None:
                steer_on = (int(round((onset + sw0) / frame_s)), int(round((onset + sw1) / frame_s)))
            elif steer:
                steer_on = (0, 10 ** 9)                            # no onset in the metadata: the whole clip
            seed_all(args.seed)
            t0 = time.time()
            outs, texts, step_tids = [], [], []
            if reader is not None:
                reader.begin()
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
                        if steer_on:
                            k = len(step_tids)
                            steer.set(args.steer_alpha * steer_scale if steer_on[0] <= k < steer_on[1] else 0.0)
                        if reader is not None:
                            reader.frame = i                       # the user frame this step consumes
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
            if steer:
                steer.set(0.0)
            if args.out_format == "wav":
                sphn.write_wav(str(dst / out_name), y.astype(np.float32), sr)
            else:                                                  # 16-bit FLAC, the samples a PCM-16 wav would hold
                import soundfile as _sf
                _sf.write(str(dst / out_name), np.clip(y, -1.0, 1.0).astype(np.float32), sr, format="FLAC", subtype="PCM_16")
            (dst / f"{args.prefix}output_text.json").write_text(json.dumps(texts))
            if reader is not None:                                 # decision-tag readings (design section 20) on the FDB clips: free reading, no behaviour change
                ev0_f = int(round(float(ts[0]) / frame_s)) if ts else None
                ev1_f = int(round(float(ts[1]) / frame_s)) if ts else None
                sampled = {k: t for k, t in enumerate(step_tids) if t in reader.ids}
                np.savez_compressed(dst / f"{args.prefix}tag.npz", **reader.arrays())
                (dst / f"{args.prefix}tag.json").write_text(json.dumps(reader.summary(ev0_f, ev1_f, sampled), indent=1), encoding="utf-8")
            if forced:
                (dst / f"{args.prefix}force.json").write_text(json.dumps(forced.info(frame_s), indent=1), encoding="utf-8")
            if hid:
                # step k consumed user frame k, i.e. audio up to (k + 1) * 80 ms; keep the steps inside the window
                arrs = hid.arrays()
                n_steps = len(step_tids)
                bad = {k: v.shape[0] for k, v in arrs.items() if v.shape[0] != n_steps}
                if bad:
                    print(f"[dump] WARNING {task}/{cid}: {n_steps} steps but layer rows {bad}", flush=True)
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
