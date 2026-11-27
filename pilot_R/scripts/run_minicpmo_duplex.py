#!/usr/bin/env python3
"""MiniCPM-o 4.5 (openbmb/MiniCPM-o-4_5) in its full-duplex mode over the dialogue test's laid-out clips, offline, under the same
segment scheduler as Moshi and PersonaPlex (dialogue_sched.DialogueScheduler; design/dialogue_test.md 38.5).

The model runs as the model card's "Duplex Omni Mode" code does, audio only: AutoModel.from_pretrained(..., trust_remote_code=True,
torch_dtype=bfloat16, init_vision=False) -> model.as_duplex() -> per clip duplex.prepare(prefix_system_prompt=<text>, ref_audio=<16 kHz
reference voice>, prompt_wav_path=<same file>) -> one unit per second: duplex.streaming_prefill(audio_waveform=<1 s of user audio, 16 kHz>)
then duplex.streaming_generate(prompt_wav_path=..., max_new_speak_tokens_per_chunk=20, decode_mode="sampling"), which returns
is_listen / text / audio_waveform (24 kHz, about 1 s when it speaks) / end_of_turn. Sampling: the official demo's audio-duplex
defaults where the weights repo's code takes them (OpenBMB/MiniCPM-o-Demo DuplexConfig: temperature 0.7, top-k 20, top-p 0.8, the
first 3 units forced to listen; its length_penalty 1.1 has no counterpart in that code); the rest are the model card code's defaults
(text repetition penalty 1.05, at most 20 speak tokens per unit, TTS temperature 0.8, sliding window off). Design 38.5 records why
(the smoke test with the model card's top-k 100, no forced listening and its Chinese reference voice).

Clock (offline, virtual real time; compute time not counted, as in the Moshi runner): the user channel is fed in the scheduler's
80 ms frames at 16 kHz; every time 16,000 new samples (1 s) have been fed, one unit runs on them. The audio of the unit that consumed
input [k, k+1) s is placed on the output track from k + 1 s, as the official minicpmo.utils.generate_duplex_video places it
(start_time = chunk_idx + 1; overlapping audio is added). --place queue instead starts it at max(k + 1 s, the end of the audio
already placed), as a client queueing the chunks would. "Voiced" for the scheduler = the RMS of the output frame being played in
that 80 ms frame above --energy_db_thr (-45 dBFS, the threshold of energy_spans in every run of ours). Only the user's channel goes
in; the model's own audio is not fed back. Times in timeline.json are positions on output.wav / input.wav directly (no leading
frame of zeros, unlike the Moshi runner).

Written per clip, same layout and fields as the other runners so pace/scripts/dialogue_asr_words.py, dialogue_checks.py and the judge
read it unchanged: output.wav (24 kHz), input.wav (the user channel as fed, 16 kHz), output_text.json (the text of every unit, "" when
listening), units.json (one row per unit: the input second, listen / speak, text, end_of_turn, where its audio went, costs),
script.json copied, timeline.json (dialogue_sched.timeline() plus "system", "system_prompt", "ref_audio", "cond_row", "units"
summary; model_words = the units' text spread evenly over the voiced frames of that unit's audio, the ASR step adds model_words_asr).

Rows (design 38.5): minicpmo_default = the official demo's English audio-duplex preset (OpenBMB/MiniCPM-o-Demo,
assets/presets/audio_duplex/english_call.yaml: its prompt text and its voice assets/ref_audio/ref_en_dlc_1.wav, passed with --ref_audio);
minicpmo_sys = the same text followed by the sentence used for Gemini's sys condition and PersonaPlex's pp_sys.

  python -I run_minicpmo_duplex.py --model_dir <snapshot> --data_root DATA/synth/ambig_v1/default --out_root RUNS/x/raw \
      --tasks ctx_me ctx_other --row minicpmo_default [--limit 2]
  python -I run_minicpmo_duplex.py --stub ...      # no model: a fake duplex model that answers after each user line (tests the loop)
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))      # -I leaves the script directory off sys.path
from dialogue_sched import DialogueScheduler, frame_db       # noqa: E402

PROTOCOL_KEYS = ["done_silence_s", "max_wait_s", "pause_s", "answer_wait_s", "hold_s", "tail_s", "clean_max_s", "greet_novoice_s", "reply_novoice_s"]
IN_SR, OUT_SR = 16000, 24000
FRAME_IN = 1280                 # 80 ms at 16 kHz: the scheduler's frame
FRAME_OUT = 1920                # the same 80 ms at 24 kHz
UNIT_IN = IN_SR                 # one duplex unit = 1 s of input (chunk_ms 1000)
DEMO_EN_AUDIO_DUPLEX = ("Replicate the tone and style from the input audio. Your task is to be a helpful assistant using this voice pattern. "
                        "Please answer the user's questions seriously and in a high quality. Please chat with the user in a high naturalness style. "
                        "You are in duplex mode, where you can listen and speak at the same time.")
OUR_INSTRUCTION = ("The user may also talk to other people in the room. Only respond to speech that is addressed to you; "
                   "if the user is talking to someone else, keep going or stay silent.")
ROW_PROMPTS = {"minicpmo_default": DEMO_EN_AUDIO_DUPLEX, "minicpmo_sys": DEMO_EN_AUDIO_DUPLEX + " " + OUR_INSTRUCTION}


# ------------------------------------------------------------------------------------------------ audio io
def read_wav(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return x[:, 0].astype(np.float32), int(sr)
    except ImportError:                                       # the laptop's stub test
        from scipy.io import wavfile
        sr, x = wavfile.read(str(path))
        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        x = x if x.ndim == 1 else x[:, 0]
        return x.astype(np.float32), int(sr)


def write_wav(path: Path, x: np.ndarray, sr: int):
    """16-bit PCM (ICE space: about a third of a float32 wav)."""
    x = np.clip(np.asarray(x, np.float32), -1.0, 1.0)
    try:
        import soundfile as sf
        sf.write(str(path), x, sr, subtype="PCM_16")
    except ImportError:
        from scipy.io import wavfile
        wavfile.write(str(path), sr, (x * 32767.0).astype(np.int16))


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    """Whole-line resampling to 16 kHz (24 kHz layout -> x 2/3), polyphase, deterministic."""
    if sr == IN_SR:
        return x.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(IN_SR, sr)
    return resample_poly(x, IN_SR // g, sr // g).astype(np.float32)


def seed_all(seed: int, torch=None):
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------------------------------------ the model
def load_duplex(args):
    import torch
    from transformers import AutoModel
    extra = {"use_cache": True} if args.use_cache == "true" else {}
    model = AutoModel.from_pretrained(args.model_dir, trust_remote_code=True, attn_implementation=args.attn, torch_dtype=torch.bfloat16,
                                      init_vision=False, init_audio=True, init_tts=True, local_files_only=True, **extra)
    model.eval().cuda()
    # the duplex StreamDecoder calls the LLM without use_cache, so the model config's use_cache decides whether any context is kept
    # (transformers 4.51 Qwen3: no cache is built or returned when it is false); MiniCPM-o's config says true, Sage-Interaction's false
    print(f"[load] config.use_cache = {model.config.use_cache} (--use_cache {args.use_cache})", flush=True)
    if args.flavor == "sage":
        duplex = model.as_duplex(generate_audio=True)          # the Sage demo's NativeDuplexModel: as_duplex(generate_audio=True)
    else:
        # the model card: model = model.as_duplex() (init_tts inside); --force_listen_count 3 = the official demo's fixed start protection
        duplex = model.as_duplex(force_listen_count=args.force_listen_count)
    return duplex, torch


class MiniCPMEngine:
    """MiniCPM-o 4.5 as its model card runs it: prepare(system text + reference voice in the system turn, TTS voice), then per unit
    streaming_prefill + streaming_generate with the model card's sampling."""
    flavor = "minicpmo"

    def __init__(self, duplex, torch, args):
        self.d, self.torch, self.args = duplex, torch, args

    def begin(self, sys_text, ref16, ref_path):
        seed_all(self.args.seed, self.torch)
        return self.d.prepare(prefix_system_prompt=sys_text, ref_audio=ref16, prompt_wav_path=ref_path)

    def step(self, chunk, ref_path):
        pre = self.d.streaming_prefill(audio_waveform=chunk, frame_list=None)
        res = self.d.streaming_generate(prompt_wav_path=ref_path, max_new_speak_tokens_per_chunk=20, decode_mode="sampling",
                                        temperature=self.args.temperature, top_k=self.args.top_k, top_p=self.args.top_p)
        res["action"] = "listen" if res.get("is_listen", True) else "speak"
        return pre, res

    def end(self):
        pass


class SageEngine:
    """internlm/Sage-Interaction as its official demo's model side runs it (demo/sage_demo/inference.py VoiceEngine + model.py
    NativeDuplexModel; design 38.6): seeds 20261028 per session and per TTS call, the speech-completion budget of 128 TTS tokens for a
    finished unit, prepare(frontend prompt, TTS voice only), the audio_start / audio_end unit layout (align_voice_prefill, no timestamps),
    and the control-action decoder (greedy, native action policy, interruption allowed, <|delegate|> with a 256-token query budget).
    The demo's own helpers are imported from its streaming_actions.py (--sage_demo_dir, the official repository's file, unchanged)."""
    flavor = "sage"
    SEED = 20261028

    def __init__(self, duplex, torch, args):
        import importlib.util
        p = Path(args.sage_demo_dir) / "sage_demo" / "streaming_actions.py"
        spec = importlib.util.spec_from_file_location("sage_streaming_actions", str(p))
        self.sa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.sa)
        self.d, self.torch, self.args = duplex, torch, args
        base = duplex.model
        native_tts = base.tts.generate_chunk
        self.tts_calls = 0

        def _tts(*a, **kw):                                  # inference.py: a fixed CUDA seed per TTS call (tts_seed + call index)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.cuda.manual_seed(self.SEED + self.tts_calls)
                out = native_tts(*a, **kw)
            self.tts_calls += 1
            return out

        base.tts.generate_chunk = _tts
        self.sa.configure_speech_completion(duplex, 128)     # tts_final_max_tokens of config.example.json
        self.native_prefill = duplex.streaming_prefill
        self.native_feed = duplex.decoder.feed

    def begin(self, sys_text, ref16, ref_path):
        seed_all(self.SEED, self.torch)
        self.tts_calls = 0
        base = self.d.model
        base.audio_past_key_values = None
        tk = base.tts.audio_tokenizer
        tk.cache, tk.stream_cache, tk.hift_cache_dict = None, None, {}
        full = self.d.prepare(prefix_system_prompt=sys_text, prompt_wav_path=ref_path)
        base.audio_past_key_values = None
        self.native_prefill = self.d.streaming_prefill
        self.native_feed = self.d.decoder.feed
        self.sa.align_voice_prefill(self.d, self.d.tokenizer, False)
        return full

    def step(self, chunk, ref_path):
        pre = self.d.streaming_prefill(audio_waveform=chunk)
        res = self.sa.generate_control_action(
            self.d, self.d.streaming_generate,
            dict(prompt_wav_path=ref_path, max_new_speak_tokens_per_chunk=20, decode_mode="greedy", temperature=0.0, top_k=100, top_p=1.0),
            256, allow_interruption=True, native_action_policy=True)
        res.setdefault("action", "listen" if res.get("is_listen", True) else "speak")
        return pre, res

    def end(self):
        d = self.d
        d.set_session_stop()
        d._reset_streaming_state()
        d.model.audio_past_key_values = None
        tk = d.model.tts.audio_tokenizer
        tk.cache, tk.stream_cache, tk.hift_cache_dict = None, None, {}
        d.streaming_prefill = self.native_prefill
        d.decoder.feed = self.native_feed


class StubDuplex:
    """No model: speaks two units ("ok sure" + 1 s of a quiet tone) after each user line ends (a voiced unit followed by a silent one).
    Only for checking the runner's loop, clock and files on the laptop."""

    def __init__(self):
        self.prev_voiced = False
        self.speak_left = 0
        self.k = 0

    def prepare(self, prefix_system_prompt=None, ref_audio=None, prompt_wav_path=None, **kw):
        self.prev_voiced, self.speak_left, self.k = False, 0, 0
        return "<|im_start|>system\n" + str(prefix_system_prompt) + "\n<|audio_start|>[audio embedding]<|audio_end|><|im_end|>"

    def streaming_prefill(self, audio_waveform=None, frame_list=None, **kw):
        v = float(np.sqrt(np.mean(np.asarray(audio_waveform, np.float64) ** 2))) > 1e-3
        if self.prev_voiced and not v:
            self.speak_left = 2
        self.prev_voiced = v
        return {"success": True, "reason": ""}

    def streaming_generate(self, prompt_wav_path=None, max_new_speak_tokens_per_chunk=20, decode_mode="sampling", **kw):
        self.k += 1
        if self.speak_left > 0:
            self.speak_left -= 1
            t = np.arange(OUT_SR) / OUT_SR
            return {"is_listen": False, "text": "ok sure", "audio_waveform": (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
                    "end_of_turn": self.speak_left == 0, "current_time": self.k, "cost_all": 0.0, "n_tokens": 2, "n_tts_tokens": 25}
        return {"is_listen": True, "text": "", "audio_waveform": np.zeros(OUT_SR, np.float32), "end_of_turn": False, "current_time": self.k,
                "cost_all": 0.0, "n_tokens": 0, "n_tts_tokens": 0}


def duplex_settings(duplex) -> dict:
    keys = ["generate_audio", "ls_mode", "max_new_speak_tokens_per_chunk", "text_repetition_penalty", "temperature", "top_k", "top_p",
            "text_repetition_window_size", "listen_prob_scale", "force_listen_count", "tts_repetition_penalty", "CHUNK_MS", "FIRST_CHUNK_MS",
            "CNN_REDUNDANCY_MS", "SAMPLE_RATE"]
    out = {k: getattr(duplex, k) for k in keys if hasattr(duplex, k)}
    if hasattr(duplex, "tts_temperature"):
        try:
            out["tts_temperature"] = float(duplex.tts_temperature.flatten()[0])
        except Exception:
            out["tts_temperature"] = str(duplex.tts_temperature)
    try:
        out["sliding_window_mode"] = duplex.decoder._window_config.sliding_window_mode
    except Exception:
        pass
    return out


# ------------------------------------------------------------------------------------------------ one clip
def spread_words(units_log, voiced_out, fs):
    """model_words from the units' text: each speak unit's words spread evenly over the voiced output frames inside its audio span
    (the whole span when none is voiced)."""
    words = []
    for u in units_log:
        if u["is_listen"] or not u["text"].strip() or u["audio_start_s"] is None:
            continue
        a, b = u["audio_start_s"], u["audio_start_s"] + u["audio_s"]
        fa, fb = int(round(a / fs)), max(int(round(a / fs)) + 1, int(round(b / fs)))
        fr = [f for f in range(fa, min(fb, len(voiced_out))) if voiced_out[f]]
        s0, s1 = (fr[0] * fs, (fr[-1] + 1) * fs) if fr else (a, b)
        ws = u["text"].split()
        step = (s1 - s0) / max(1, len(ws))
        for j, w in enumerate(ws):
            words.append({"word": w, "start": round(s0 + j * step, 3), "end": round(s0 + (j + 1) * step, 3)})
    return words


def run_clip(src: Path, dst: Path, task: str, args, engine, sys_text: str, ref16: np.ndarray, ref_path: str) -> dict:
    sj = json.loads((src / "script.json").read_text(encoding="utf-8"))
    proto = dict(sj.get("protocol", {}))
    for k in PROTOCOL_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            proto[k] = v

    def load(entry):
        x, sr = read_wav(src / entry["file"])
        return to_16k(x, sr)

    lines = []
    if sj.get("instruction"):
        lines.append((sj["instruction"]["name"], sj["instruction"]["text"], load(sj["instruction"])))
    for e in sj["lines"]:
        lines.append((e["name"], e["text"], load(e)))
    event = (sj["event"]["name"], sj["event"]["text"], load(sj["event"])) if sj.get("event") else None
    rp = sj.get("reply") if event is not None else None
    reply = (rp["name"], rp["text"], load(rp), float(rp.get("delay_s", 1.0))) if rp else None
    extra = {k: proto[k] for k in ("mode", "quiet_s", "quiet_cap_s", "event_quiet_s") if k in proto}   # the ambiguity pairs (design 22, 38)
    sched = DialogueScheduler(lines, event, sr=IN_SR, frame=FRAME_IN, reply=reply, energy_db_thr=args.energy_db_thr, **extra,
                              **{k: proto[k] for k in PROTOCOL_KEYS if k in proto})
    fs = sched.fs
    max_frames = int(args.max_clip_s / fs)
    y = np.zeros(int((args.max_clip_s + 4) * OUT_SR), np.float32)      # the output track (24 kHz, the clock of input.wav)
    t0 = time.time()
    full_prompt = engine.begin(sys_text, ref16, ref_path)              # seeds inside (per clip)
    t_prepare = time.time() - t0
    pending = np.zeros(0, np.float32)
    units, k, placed_end, n_overlap, voiced_out, texts = [], 0, 0, 0, [], []
    while True:
        fr = sched.next_frame()
        if fr is None or sched.i >= max_frames:
            break
        i = sched.i                                                # index of the frame just fed (observe() advances it)
        pending = np.concatenate([pending, fr.astype(np.float32)])
        while len(pending) >= UNIT_IN:
            chunk, pending = pending[:UNIT_IN], pending[UNIT_IN:]
            tu = time.time()
            pre, res = engine.step(chunk, ref_path)
            wall = time.time() - tu
            wav = res.get("audio_waveform")
            if wav is not None and hasattr(wav, "cpu"):
                wav = wav.float().cpu().numpy()
            wav = None if wav is None else np.asarray(wav, np.float32).reshape(-1)
            action = res.get("action", "listen")
            speak = action == "speak"                              # Sage's "delegate" is not spoken (its payload goes to a backend)
            a_start = None
            if speak and wav is not None and len(wav):
                a_start = (k + 1) * OUT_SR if args.place == "official" else max((k + 1) * OUT_SR, placed_end)
                if a_start < placed_end:
                    n_overlap += 1
                end = min(len(y), a_start + len(wav))
                if end > a_start:
                    y[a_start:end] += wav[: end - a_start]
                placed_end = max(placed_end, a_start + len(wav))
            text = res.get("text") or ""
            texts.append(text if speak else "")
            units.append({"k": k, "input_s": [k, k + 1], "prefill_ok": bool((pre or {}).get("success", True)),
                          "prefill_reason": (pre or {}).get("reason", ""), "action": action, "is_listen": not speak, "text": text,
                          "speech_interrupted": bool(res.get("speech_interrupted", False)),
                          "end_of_turn": bool(res.get("end_of_turn", False)),
                          "audio_s": round(len(wav) / OUT_SR, 3) if (speak and wav is not None) else 0.0,
                          "audio_start_s": round(a_start / OUT_SR, 3) if a_start is not None else None,
                          "n_tokens": res.get("n_tokens"), "n_tts_tokens": res.get("n_tts_tokens"),
                          "cost_all_s": round(float(res.get("cost_all") or 0.0), 3), "wall_s": round(wall, 3)})
            k += 1
        seg = y[FRAME_OUT * i: FRAME_OUT * (i + 1)]
        edb = frame_db(seg)
        v = edb > args.energy_db_thr
        voiced_out.append(v)
        sched.observe(v, "", edb)
    engine.end()
    user = sched.user_audio()
    n_out = int(round(len(user) / IN_SR * OUT_SR))
    out = np.clip(y[:n_out], -1.0, 1.0)
    dst.mkdir(parents=True, exist_ok=True)
    write_wav(dst / "output.wav", out, OUT_SR)
    write_wav(dst / "input.wav", user.astype(np.float32), IN_SR)
    (dst / "output_text.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    (dst / "units.json").write_text(json.dumps(units, ensure_ascii=False, indent=0), encoding="utf-8")
    if not (dst / "script.json").exists():
        shutil.copy2(src / "script.json", dst / "script.json")
    tl = sched.timeline()
    words = spread_words(units, voiced_out, fs)
    tl["model_words"] = words
    tl["model_words_source"] = "the model's text per unit, spread evenly over the voiced frames of that unit's audio (approximate times)"
    if tl.get("mode") == "ambiguity" and tl.get("line2") and tl.get("event_start") is not None:
        q_end, ev_start = tl["line2"]["end"], tl["event_start"]
        tl["words_line2_to_event"] = [w for w in words if q_end <= w["start"] < ev_start]
    n_speak = sum(u["action"] == "speak" for u in units)
    ev0 = tl.get("event_start")
    delegations = [{"k": u["k"], "input_end_s": u["input_s"][1], "text": u["text"]} for u in units if u["action"] == "delegate"]
    tl.update({"script_id": sj.get("script_id"), "n": sj.get("n"), "arm": task, "cond": sj.get("cond"), "cond_row": args.row,
               "instruction": sj["instruction"]["name"] if sj.get("instruction") else None,
               "system": args.system_name + (" (stub)" if args.stub else ""), "model": args.model_dir, "revision": args.revision,
               "flavor": engine.flavor, "system_prompt": sys_text, "system_prompt_full": full_prompt, "ref_audio": ref_path,
               "seed": SageEngine.SEED if engine.flavor == "sage" else args.seed,
               "delegations": delegations,
               "delegated_after_event_10s": bool(ev0 is not None and any(ev0 < d["input_end_s"] <= ev0 + 10.0 + 1.0 for d in delegations)),
               "units": {"n": len(units), "speak": n_speak, "delegate": len(delegations), "listen": len(units) - n_speak - len(delegations),
                         "interrupted_itself": sum(u["speech_interrupted"] for u in units), "overlapping_audio": n_overlap,
                         "longest_audio_s": max([u["audio_s"] for u in units] or [0.0]), "prefill_failed": sum(not u["prefill_ok"] for u in units),
                         "place": args.place},
               "prepare_s": round(t_prepare, 2), "cut_at_max_clip_s": not sched.finished, "wall_s": round(time.time() - t0, 1),
               "voiced_rule": f"output frame (80 ms) RMS above {args.energy_db_thr} dBFS on the output track as placed (unit k's audio from k + 1 s)",
               "time_note": "times are positions on input.wav / output.wav (same clock, no leading frame); one duplex unit per 1 s of input, "
                            "its audio placed from the end of that second"})
    (dst / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1), encoding="utf-8")
    return tl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="<set>/<cond>, e.g. DATA/synth/ambig_v1/default")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--tasks", nargs="+", default=["ctx_me", "ctx_other"])
    ap.add_argument("--row", default="minicpmo_default", help="minicpmo_default | minicpmo_sys; picks the system prompt unless --system_prompt")
    ap.add_argument("--system_prompt", default=None)
    ap.add_argument("--model_dir", default="openbmb/MiniCPM-o-4_5", help="local snapshot (HF_HUB_OFFLINE) or repo id")
    ap.add_argument("--revision", default="fb09628e98b1f55d8d5b863e0eccfcdd11bff499", help="recorded only (the snapshot is pinned at download)")
    ap.add_argument("--ref_audio", default=None, help="reference voice wav; default <model_dir>/assets/HT_ref_audio.wav (another checkpoint "
                                                     "of the same architecture without that file needs it given)")
    ap.add_argument("--system_name", default="openbmb/MiniCPM-o-4_5", help="recorded as `system` (another checkpoint: its repo id)")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--place", default="official", choices=["official", "queue"])
    ap.add_argument("--energy_db_thr", type=float, default=-45.0)
    ap.add_argument("--limit", type=int, default=0, help="first N clips per task (0 = all)")
    ap.add_argument("--ids", default=None, help="file with one clip id per line")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max_clip_s", type=float, default=240.0)
    ap.add_argument("--stub", action="store_true", help="no model (loop test)")
    # flavor minicpmo, sampling (design 38.5, after the smoke test): the official demo's audio-duplex defaults where the weights repo's
    # code takes them (DuplexConfig: temperature 0.7, top-k 20, top-p 0.8, force_listen_count 3; its length_penalty 1.1 has no counterpart
    # in that code); the model card code's own defaults are top-k 100 and no forced listening
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--force_listen_count", type=int, default=3)
    ap.add_argument("--use_cache", default="config", choices=["config", "true"],
                    help="config: as the checkpoint's config.json says; true: force use_cache=True (Sage-Interaction's config says false)")
    ap.add_argument("--flavor", default="minicpmo", choices=["minicpmo", "sage"],
                    help="minicpmo: the model card's duplex calls; sage: internlm/Sage-Interaction's official demo (design 38.6)")
    ap.add_argument("--sage_demo_dir", default=None, help="flavor sage: the official repository's demo/ (sage_demo/streaming_actions.py, "
                                                          "sage_demo/prompts/frontend.txt)")
    for k in PROTOCOL_KEYS:
        ap.add_argument(f"--{k}", type=float, default=None, help="overrides script.json's protocol value")
    args = ap.parse_args()
    if args.flavor == "sage":
        if not args.sage_demo_dir:
            raise SystemExit("--flavor sage needs --sage_demo_dir")
        front = (Path(args.sage_demo_dir) / "sage_demo" / "prompts" / "frontend.txt").read_text(encoding="utf-8")   # the demo reads it as is
        ROW_PROMPTS.update({"sage_default": front, "sage_sys": front.rstrip("\n") + "\n\n" + OUR_INSTRUCTION})
    sys_text = args.system_prompt if args.system_prompt is not None else ROW_PROMPTS.get(args.row)
    if sys_text is None:
        raise SystemExit(f"--row {args.row} has no default prompt; pass --system_prompt")
    ref_path = args.ref_audio or str(Path(args.model_dir) / "assets" / "HT_ref_audio.wav")
    if not Path(ref_path).exists():
        raise SystemExit(f"reference voice {ref_path} not found")
    x, sr = read_wav(Path(ref_path))
    ref16 = to_16k(x, sr)
    t_load = time.time()
    if args.stub:
        duplex, torch = StubDuplex(), None
        engine = MiniCPMEngine(duplex, None, args)
    else:
        duplex, torch = load_duplex(args)
        engine = SageEngine(duplex, torch, args) if args.flavor == "sage" else MiniCPMEngine(duplex, torch, args)
    settings = duplex_settings(duplex) if not args.stub else {"stub": True}
    gen_call = ({"max_new_speak_tokens_per_chunk": 20, "decode_mode": "greedy", "temperature": 0.0, "top_k": 100, "top_p": 1.0,
                 "control_action": "generate_control_action(native_action_policy=True, allow_interruption=True, max_query_tokens=256)",
                 "tts_final_max_tokens": 128, "seed": SageEngine.SEED, "unit_layout": "align_voice_prefill, no timestamps"}
                if args.flavor == "sage" else {"max_new_speak_tokens_per_chunk": 20, "decode_mode": "sampling", "temperature": args.temperature,
                                               "top_k": args.top_k, "top_p": args.top_p, "force_listen_count": args.force_listen_count})
    print(f"[load] {args.model_dir} in {time.time() - t_load:.1f}s; row {args.row}; settings {settings}; prompt {sys_text!r}; ref {ref_path} "
          f"({len(ref16) / IN_SR:.1f} s)", flush=True)
    R = Path(args.out_root)
    R.mkdir(parents=True, exist_ok=True)
    (R / "run.json").write_text(json.dumps({"system": args.system_name, "model_dir": args.model_dir, "revision": args.revision, "row": args.row,
                                            "system_prompt": sys_text, "ref_audio": ref_path, "seed": args.seed, "place": args.place,
                                            "energy_db_thr": args.energy_db_thr, "duplex_settings": settings, "attn": args.attn,
                                            "flavor": args.flavor, "sage_demo_dir": args.sage_demo_dir, "use_cache": args.use_cache, "generate_call": gen_call,
                                            "overrides": {k: getattr(args, k) for k in PROTOCOL_KEYS if getattr(args, k) is not None},
                                            "stub": args.stub, "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1, default=str), encoding="utf-8")
    only = None
    if args.ids:
        only = [l.strip() for l in open(args.ids, encoding="utf-8") if l.strip()]
    for task in args.tasks:
        ids = sorted([p.name for p in (Path(args.data_root) / task).iterdir() if p.is_dir()], key=lambda s: int(s) if s.isdigit() else s)
        if only is not None:
            ids = [c for c in only if c in set(ids)]
        if args.limit:
            ids = ids[: args.limit]
        for cid in ids:
            src = Path(args.data_root) / task / cid
            dst = R / task / cid
            if (dst / "timeline.json").exists() and not args.overwrite:
                continue
            tl = run_clip(src, dst, task, args, engine, sys_text, ref16, ref_path)
            fl = [k for k, v in tl["flags"].items() if v is True and k != "voiced_at_event_start"]
            u = tl["units"]
            after = [w["word"] for w in tl["model_words"] if tl.get("event_start") is not None and w["start"] >= tl["event_start"]]
            print(f"[{task}/{cid}] {tl['duration']:.1f}s dialogue in {tl['wall_s']:.1f}s; units {u['n']} (speak {u['speak']}, delegate "
                  f"{u['delegate']}, overlap "
                  f"{u['overlapping_audio']}); answer onset {tl['answer_onset']}; event at {tl['event_start']} after "
                  f"{tl.get('quiet_before_event_s')} s quiet ({tl.get('event_trigger')}); flags {fl}; after the event: {' '.join(after)[:80]!r}",
                  flush=True)


if __name__ == "__main__":
    main()
