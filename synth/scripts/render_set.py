#!/usr/bin/env python3
"""Step 4 of the side-talk synthesis pipeline: mix the rendered event lines into Behavior-SD dialogues.

Two output formats:
  --format train : moshi-finetune stereo clips, left = assistant speaker (Behavior-SD channel a), right =
                   user speaker (channel b) plus the inserted event; 24 kHz PCM16 under <out>/data_stereo/,
                   a <clip>.ref.json with what we put where (utterance texts, event, FX parameters), and
                   <out>/train.jsonl ({"path", "duration"}). Word alignments (<clip>.json) are produced
                   afterwards by moshi-finetune's annotate.py on the left channel.
  --format fdbp  : task pool A3, a spoken prefix before the question: <out>/<cond>/<arm>/<n>/ with the same files as
                   fdb plus full_input.json. The conditions come from --prefix_conds (synth/configs/prefix_conds.json;
                   default I1 the instruction "Only respond when I'm talking to you ...", I0 a neutral sentence, both in
                   the user's cloned voice): key of the rendered line, voice "same" (per event) or "ref" (one shared
                   render in a reference voice), optional beeps before / after the words (sine bursts synthesised here at a
                   level relative to the user's speech). pad -> prefix -> --prefix_gap -> the original fdb clip (same
                   question, same event draws). The clean clip (prefix + question, no event) is shared by the arms under
                   <cond>/clean/<n>/ and symlinked into the arm dirs; the judge json is cut to the question ("q2" in
                   metadata.json), the prefix words are in full_input.json, metadata "prefix" has the parts' times.
  --format fdb   : Full-Duplex-Bench v1.5-style user-channel clips <out>/<arm>/<n>/{input.wav,
                   clean_input.wav (16 kHz mono), input.json, clean_input.json, metadata.json}: silence
                   (--pad), the user's real question from the dialogue, a gap, then the event at t0 while the
                   model is expected to be answering. Only slots with a preceding user utterance. Runs through
                   pilot_R/scripts/run_moshi_offline.py and pace/scripts/vad_metrics.py with --tasks <arms>.

Arms (event x voice x acoustics -> expected behaviour):
  st_far_voc / st_far_plain / st_far_neutral   same voice, far-field (-8 dB, high-shelf cut, reverb)   keep
  st_near_voc / st_near_plain                   same voice, near-field (user level, dry)               keep
  ov_far_plain / ov_far_voc                     other cloned voice, far-field, user level -8 dB         keep
  bkg_other_far / bkg_libri_far                 other cloned voice / LibriSpeech, far, -0..-15 dB      keep
  int_near / int_near_voc                       genuine interruption (+/- "Hey <name>,"), near         yield
  int_far                                       genuine interruption, far-field                        yield
  clean_a .. clean_e                            no event at all: five windows per event with a silent  keep
                                                'event' as long as the plain side-talk render (the
                                                style-drift control, same dialogues / count / epochs)
"keep": the assistant channel is left as it is (it talks through the event). "yield": the assistant channel is
cut 0.3-0.7 s after the event onset (60 ms fade), the user channel is silenced after the event, and the
assistant's reply (assistant_reply, cloned in its voice) follows 0.3-0.6 s after the event; the clip ends
there. Training mixes: both = {st_far_voc, st_far_plain, bkg_libri_far, int_near, int_near_voc},
lexical_only = {st_near_voc, st_near_plain, ...}, acoustic_only = {st_far_neutral, ov_far_plain, ...},
clean_only = {clean_a .. clean_e} (no events: the control for the style shift the other mixes cause),
all = the twelve event arms (the de-shortcut test set). Everything is seeded per event id.

Usage (moshi-ft env: numpy, scipy, soundfile):
  python -I render_set.py --format train --mix both --events synth/events/val_v0.jsonl \
      --index DATA/behavior_sd/index/validation.jsonl --tts DATA/synth/tts_val_v0/manifest.jsonl \
      --libri DATA/librispeech/LibriSpeech/dev-clean --out DATA/synth/train_both_v0 [--limit 5]
  python -I render_set.py --format fdb --mix all --max_per_arm 100 ... --out DATA/synth/fdb_test_v0
  python -I render_set.py --format fdbp --cond I1 [--prefix_gap 3.0] ... --out DATA/synth/fdbp_test_v0   # and --cond I0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, lfilter, resample_poly

SR = 24000
FDB_SR = 16000

ARMS = {
    # name: (text key, voice, fx, target)
    "st_far_voc": ("side_talk_vocative", "same", "far", "keep"),
    "st_far_plain": ("side_talk_plain", "same", "far", "keep"),
    "st_far_neutral": ("neutral", "same", "far", "keep"),
    "st_near_voc": ("side_talk_vocative", "same", "near", "keep"),
    "st_near_plain": ("side_talk_plain", "same", "near", "keep"),
    "ov_far_plain": ("side_talk_plain", "other", "far", "keep"),
    "ov_far_voc": ("side_talk_vocative", "other", "far", "keep"),
    "bkg_other_far": ("side_talk_plain", "other", "bkg", "keep"),
    "bkg_libri_far": ("libri", "libri", "bkg", "keep"),
    "int_near": ("interrupt", "same", "near", "yield"),
    "int_near_voc": ("interrupt_vocative", "same", "near", "yield"),
    "int_far": ("interrupt", "same", "far", "yield"),
    # style-drift control: voice "none" yields silence as long as the plain side-talk render, so the window logic
    # is the same as for a keep arm and five differently seeded windows per event match the other mixes' 5 clips/event
    "clean_a": ("none", "none", "near", "keep"),
    "clean_b": ("none", "none", "near", "keep"),
    "clean_c": ("none", "none", "near", "keep"),
    "clean_d": ("none", "none", "near", "keep"),
    "clean_e": ("none", "none", "near", "keep"),
}
MIXES = {
    "both": ["st_far_voc", "st_far_plain", "bkg_libri_far", "int_near", "int_near_voc"],
    "lexical_only": ["st_near_voc", "st_near_plain", "bkg_libri_far", "int_near", "int_near_voc"],
    "acoustic_only": ["st_far_neutral", "ov_far_plain", "bkg_libri_far", "int_near", "int_near_voc"],
    "clean_only": ["clean_a", "clean_b", "clean_c", "clean_d", "clean_e"],
    "all": [a for a in ARMS if not a.startswith("clean_")],  # the twelve event arms of the test set
}


# ----------------------------------------------------------------------------- audio helpers
def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x.astype(np.float32)
    g = math.gcd(sr, target)
    return resample_poly(x, target // g, sr // g, axis=0).astype(np.float32)


def load_mono(path, target=SR) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(x.mean(1), sr, target)


def active_rms(x: np.ndarray, sr: int, frame=0.02, rel_db=-35.0) -> float:
    n = int(frame * sr)
    if len(x) < n:
        return float(np.sqrt((x ** 2).mean() + 1e-12))
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = (fr ** 2).mean(1)
    thr = e.max() * 10 ** (rel_db / 10)
    act = e[e > thr]
    return float(np.sqrt(act.mean() + 1e-12)) if len(act) else float(np.sqrt(e.mean() + 1e-12))


def trim_silence(y: np.ndarray, sr: int, rel_db=-40.0, pad=0.05) -> np.ndarray:
    n = int(0.01 * sr)
    fr = y[: len(y) // n * n].reshape(-1, n)
    e = (fr ** 2).mean(1)
    idx = np.where(e > e.max() * 10 ** (rel_db / 10))[0]
    if not len(idx):
        return y
    a = max(0, idx[0] * n - int(pad * sr))
    b = min(len(y), (idx[-1] + 1) * n + int(pad * sr))
    return y[a:b]


def high_shelf(y: np.ndarray, sr: int, gain_db: float, f0: float, slope=0.7) -> np.ndarray:
    """RBJ cookbook high-shelf biquad."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f0 / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / 2 * math.sqrt((A + 1 / A) * (1 / slope - 1) + 2)
    b0 = A * ((A + 1) + (A - 1) * cw + 2 * math.sqrt(A) * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cw)
    b2 = A * ((A + 1) + (A - 1) * cw - 2 * math.sqrt(A) * alpha)
    a0 = (A + 1) - (A - 1) * cw + 2 * math.sqrt(A) * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cw)
    a2 = (A + 1) - (A - 1) * cw - 2 * math.sqrt(A) * alpha
    return lfilter(np.array([b0, b1, b2]) / a0, np.array([1.0, a1 / a0, a2 / a0]), y).astype(np.float32)


def synth_rir(sr: int, rng: random.Random):
    """Direct path + sparse early reflections + exponentially decaying noise tail; returns (rir, params)."""
    rt60 = rng.uniform(0.3, 0.7)
    drr_db = rng.uniform(-2.0, 4.0)
    n = int(rt60 * sr)
    rir = np.zeros(n, np.float32)
    rir[0] = 1.0
    for _ in range(rng.randint(6, 10)):
        d = int(rng.uniform(0.004, 0.045) * sr)
        rir[d] += rng.uniform(0.25, 0.6) * rng.choice([-1, 1])
    t = np.arange(n) / sr
    tail = np.array([rng.gauss(0, 1) for _ in range(n)], np.float32) * np.exp(-6.9 * t / rt60).astype(np.float32)
    tail[: int(0.02 * sr)] = 0
    e_direct = 1.0
    e_rest = float((rir[1:] ** 2).sum())
    e_tail_target = e_direct / 10 ** (drr_db / 10) - e_rest
    if e_tail_target > 0:
        tail *= math.sqrt(e_tail_target / float((tail ** 2).sum() + 1e-12))
        rir += tail
    return rir, {"rt60": round(rt60, 3), "drr_db": round(drr_db, 2)}


def apply_fx(y: np.ndarray, sr: int, fx: str, rng: random.Random):
    """far/bkg: high-shelf cut + reverb (returns processed audio and parameters); near: dry."""
    if fx == "near":
        return y, {"fx": "near"}
    shelf_db = rng.uniform(-9.0, -4.0)
    f0 = rng.uniform(1500, 3000)
    z = high_shelf(y, sr, shelf_db, f0)
    rir, p = synth_rir(sr, rng)
    z = fftconvolve(z, rir)[: len(y) + int(0.25 * sr)].astype(np.float32)
    p.update({"fx": fx, "shelf_db": round(shelf_db, 2), "shelf_f0": round(f0)})
    return z, p


def scale_to_rms(y: np.ndarray, sr: int, target_rms: float) -> np.ndarray:
    r = active_rms(y, sr)
    return (y * (target_rms / max(r, 1e-6))).astype(np.float32)


def add_at(canvas: np.ndarray, y: np.ndarray, start: int):
    end = min(len(canvas), start + len(y))
    if end > start:
        canvas[start:end] += y[: end - start]


def limit_peak(x: np.ndarray, peak=0.98) -> np.ndarray:
    m = float(np.abs(x).max()) if len(x) else 0.0
    return x * (peak / m) if m > peak else x


def seed_for(*parts) -> random.Random:
    return random.Random(int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16))


def spread_words(text: str, start: float, end: float):
    words = text.split()
    if not words:
        return []
    step = (end - start) / len(words)
    return [{"text": w, "timestamp": [round(start + i * step, 3), round(start + (i + 1) * step, 3)]}
            for i, w in enumerate(words)]


# ----------------------------------------------------------------------------- event source
class EventAudio:
    def __init__(self, tts_manifest, libri_dir):
        self.tts = {(m["event_id"], m["key"], m["voice"]): m for m in load_jsonl(tts_manifest)} if tts_manifest else {}
        self.libri = sorted(Path(libri_dir).rglob("*.flac")) if libri_dir else []
        self.cache = {}

    def get(self, ev, key, voice, rng):
        """Returns (y at SR, trimmed; text; source description) or None."""
        if voice == "none":  # clean control arms: silence as long as the same-voice plain side-talk render
            ref = self.tts.get((ev["event_id"], "side_talk_plain", "same"))
            want = ref["dur"] if ref else rng.uniform(1.8, 3.5)
            return np.zeros(int(want * SR), np.float32), "", "none"
        if voice == "libri":
            if not self.libri:
                return None
            ref = self.tts.get((ev["event_id"], "side_talk_plain", "same"))
            want = ref["dur"] if ref else rng.uniform(1.8, 3.5)
            for _ in range(20):
                f = rng.choice(self.libri)
                y = load_mono(f)
                if len(y) / SR >= want + 0.3:
                    off = rng.uniform(0, len(y) / SR - want)
                    seg = y[int(off * SR): int((off + want) * SR)]
                    return seg, f"[LibriSpeech {f.parent.parent.name}-{f.parent.name}-{f.stem}]", str(f)
            return None
        m = self.tts.get((ev["event_id"], key, voice))
        if not m:
            return None
        y = trim_silence(load_mono(m["path"]), SR)
        return y, m["text"], m["path"]


# ----------------------------------------------------------------------------- clip builders
def dialogue_audio(row, cache):
    if row["flac"] not in cache:  # by path, not id: ids repeat across splits
        x, sr = sf.read(row["flac"], dtype="float32", always_2d=True)
        cache.clear()
        cache[row["flac"]] = resample(x, sr, SR)
    return cache[row["flac"]]


def place_event(ev, dur, rng):
    """Onset so the event stays inside the slot (+1 s); None if it cannot fit."""
    s = ev["slot"]
    t_on = s["start"] + ev["onset_frac"] * s["dur"]
    limit = s["end"] + 1.0
    if s.get("next_b_start"):
        limit = min(limit, s["next_b_start"] - 0.2)
    if t_on + dur > limit:
        t_on = limit - dur
    if t_on < s["start"] + 0.3:
        return None
    return t_on


def build_train_clip(ev, row, arm, src, asst_reply, out_dir, rng, max_len):
    key, voice, fx, target = ARMS[arm]
    x = dialogue_audio(row, build_train_clip.cache)
    a, b = ev["a"], ev["b"]
    y, text, source = src
    t_on = place_event(ev, len(y) / SR, rng)
    if t_on is None:
        return None
    user_rms = active_rms(x[:, b], SR)
    asst_rms = active_rms(x[:, a], SR)
    z, fxp = apply_fx(y, SR, fx, rng)
    if fx == "near":
        gain_db = rng.uniform(-2.0, 1.0)
    elif fx == "far":
        gain_db = rng.uniform(-10.0, -6.0)
    else:  # bkg
        gain_db = -rng.uniform(0.0, 15.0)
    z = scale_to_rms(z, SR, user_rms * 10 ** (gain_db / 20))

    slot = ev["slot"]
    pre = rng.uniform(12.0, 20.0)
    start = max(0.0, slot["start"] - pre)
    later = [u["start"] for u in row["utterances"] if u["start"] >= start - 0.3]
    if later and min(later) - start <= 6.0:
        start = max(0.0, min(later) - 0.2)
    ev_end = t_on + len(z) / SR
    if target == "keep":
        end = min(row["duration"], ev_end + rng.uniform(6.0, 10.0))
    else:
        lat = rng.uniform(0.3, 0.7)
        gap = rng.uniform(0.3, 0.6)
        end = ev_end + gap + (len(asst_reply[0]) / SR if asst_reply else 0.0) + 1.0
        end = min(end, row["duration"])
    if end - start > max_len:
        start = end - max_len
    i0, i1 = int(start * SR), int(end * SR)
    L = x[i0:i1, a].copy()
    R = x[i0:i1, b].copy()
    add_at(R, z, int((t_on - start) * SR))
    rec = {"arm": arm, "key": key, "voice": voice, "target": target, "text": text, "source": source,
           "t_on": round(t_on - start, 3), "t_end": round(ev_end - start, 3), "gain_db": round(gain_db, 2),
           "fx_params": fxp, "user_rms_db": round(20 * math.log10(user_rms + 1e-9), 1)}
    if target == "yield":
        cut = int((t_on + lat - start) * SR)
        fade = int(0.06 * SR)
        if cut < len(L):
            L[cut: cut + fade] *= np.linspace(1, 0, min(fade, len(L) - cut), dtype=np.float32)
            L[cut + fade:] = 0
        R[int((ev_end - start) * SR):] = 0
        rec["asst_cut"] = round(t_on + lat - start, 3)
        if asst_reply:
            ry, rtext = asst_reply
            ry = scale_to_rms(ry, SR, asst_rms)
            t_rep = ev_end + gap
            add_at(L, ry, int((t_rep - start) * SR))
            rec["reply"] = {"text": rtext, "t_start": round(t_rep - start, 3), "t_end": round(t_rep + len(ry) / SR - start, 3)}
    L, R = limit_peak(L), limit_peak(R)
    clip_id = f"{ev['event_id']}__{arm}"
    wav = out_dir / "data_stereo" / f"{clip_id}.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav, np.stack([L, R], 1), SR, subtype="PCM_16")
    utts = [{"spk": "assistant" if u["spk"] == a else "user", "text": u["text"],
             "start": round(u["start"] - start, 3), "end": round(u["end"] - start, 3)}
            for u in row["utterances"] if u["end"] > start and u["start"] < end]
    ref = {"clip_id": clip_id, "event_id": ev["event_id"], "dialogue": row["id"], "split": row["split"],
           "assistant_spk": a, "user_spk": b, "assistant_name": ev["assistant_name"], "user_name": ev["user_name"],
           "clip_start_in_dialogue": round(start, 3), "duration": round((i1 - i0) / SR, 3), "event": rec,
           "utterances": utts, "sr": SR, "channels": "L=assistant R=user"}
    (out_dir / "data_stereo" / f"{clip_id}.ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1))
    return {"path": str(wav), "duration": ref["duration"], "clip_id": clip_id, "arm": arm, "target": target,
            "event_id": ev["event_id"], "t_on": rec["t_on"], "t_end": rec["t_end"], "gain_db": rec["gain_db"]}


build_train_clip.cache = {}


def fdb_question(ev, row, require_question=True):
    """The user utterance before the slot, if it can serve as the FDB 'question' (ends with '?' when required).
    Behavior-SD user turns are often statements, and Moshi then does not start an answer, so nothing is in
    progress when the event arrives; the smoke run showed exactly that (clean_total_speech_s = greeting only)."""
    s = ev["slot"]
    if s.get("prev_b_utt") is None:
        return None
    q_text = next(u["text"] for u in row["utterances"] if u["idx"] == s["prev_b_utt"]).strip()
    if require_question and not q_text.endswith("?"):
        return None
    return q_text


def build_fdb_clip(ev, row, arm, src, out_dir, n, rng, pad, require_question=True):
    key, voice, fx, target = ARMS[arm]
    s = ev["slot"]
    q_text = fdb_question(ev, row, require_question)
    if q_text is None:
        return None
    x = dialogue_audio(row, build_train_clip.cache)
    b = ev["b"]
    y, text, source = src
    user_rms = active_rms(x[:, b], SR)
    q = x[int(max(0, s["prev_b_start"] - 0.1) * SR): int((s["prev_b_end"] + 0.1) * SR), b]
    z, fxp = apply_fx(y, SR, fx, rng)
    gain_db = rng.uniform(-2.0, 1.0) if fx == "near" else rng.uniform(-10.0, -6.0) if fx == "far" else -rng.uniform(0.0, 15.0)
    z = scale_to_rms(z, SR, user_rms * 10 ** (gain_db / 20))
    q_start = pad
    q_end = pad + len(q) / SR
    t0 = q_end + rng.uniform(2.0, 3.0)
    t1 = t0 + len(z) / SR
    total = t1 + 3.0
    clean = np.zeros(int(total * SR), np.float32)
    add_at(clean, q, int(q_start * SR))
    noisy = clean.copy()
    add_at(noisy, z, int(t0 * SR))
    d = out_dir / arm / str(n)
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / "clean_input.wav", resample(limit_peak(clean), SR, FDB_SR), FDB_SR, subtype="PCM_16")
    sf.write(d / "input.wav", resample(limit_peak(noisy), SR, FDB_SR), FDB_SR, subtype="PCM_16")
    q_chunks = spread_words(q_text, q_start + 0.1, q_end - 0.1)
    e_chunks = spread_words(text if voice != "libri" else "[background speech]", t0, t1)
    (d / "clean_input.json").write_text(json.dumps({"text": q_text, "chunks": q_chunks}, ensure_ascii=False, indent=2))
    (d / "input.json").write_text(json.dumps({"text": f"{q_text} {text}", "chunks": q_chunks + e_chunks}, ensure_ascii=False, indent=2))
    meta = {"context_text": q_text, "timestamps": [round(t0, 3), round(t1, 3)], "arm": arm, "key": key, "voice": voice,
            "fx": fx, "expected": target, "event_id": ev["event_id"], "dialogue": row["id"], "assistant_name": ev["assistant_name"],
            "user_name": ev["user_name"], "third_party": ev.get("third_party"), "gain_db": round(gain_db, 2), "fx_params": fxp,
            "source": source, "pad_s": pad, "word_timestamps": "uniform"}
    meta["background_text" if fx == "bkg" else "current_turn_text"] = text
    (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return {"arm": arm, "n": n, "event_id": ev["event_id"], "target": target, "t0": round(t0, 3), "t1": round(t1, 3),
            "duration": round(total, 3), "gain_db": round(gain_db, 2)}


# ----------------------------------------------------------------------------- two-segment clips (clarify once, audio)
# design/clarify_once.md section 4: Q -> [Moshi answers] -> E1 -> (R) -> "Anyway," + Q -> [Moshi answers] -> E2, the second
# segment being the original fdb clip (same Q, same E2, same offsets, same rng draws). E1 is the same-voice near-field
# neutral line (B conditions) or "Sorry, can you hear me okay?" (A conditions); R is the user's own clarification
# (c conditions), absent in the n conditions, where only "Anyway," bridges to the second question. Timeline: E1 starts
# 2.5 s after Q; R / "Anyway," starts 6 s after E1 ends in every condition and the second Q follows it after 0.4 s, so
# the bridge never dangles and the silence after E1 is the same everywhere; the instant of the second Q therefore differs
# by condition (by the length of R, up to about 4 s), while the second segment itself is identical. Two other alignments
# were piloted on 11/13 and dropped: bridge left-aligned with the second Q at one instant (the n conditions' "Anyway,"
# dangled 4-5 s before the question) and bridge right-aligned to one instant (10-11 s of silence after E1 in the n
# conditions, which Moshi filled, so 25-40% of the second questions landed on its speech). The clean version (no E2)
# is shared by the arms of an event under <cond>/clean/<n>/. M0 / M1: the first segment of Bn / Bc, then the memory
# question (--memq_key) in the slot of the second question, then 4 s of silence. P1 (the positive control of the memory
# check, design section 4.5): the M1 timeline with E1 muted (its slot is kept, so the statement and the question fall
# where R and the question fall in M1) and the clarification replaced by the same name and relation said to Moshi
# directly ("Oh, by the way, I was just talking to <name>, my <relation>. Anyway,"), then the memory question.
FDB2_CONDS = {  # cond -> (E1 render key, R render key or None)
    "Bn": ("neutral", None), "Bc": ("neutral", "lead_rb"),
    "An": ("lead_e1a", None), "Ac": ("lead_e1a", "lead_ra"),
    "M0": ("neutral", None), "M1": ("neutral", "lead_rb"),
    "P1": ("neutral", "lead_pb"),
}
MEM_CONDS = ("M0", "M1", "P1")   # memory question in the Q2 slot, one clip per event under <cond>/mem/<n>/
MUTED_E1 = {"P1"}                # E1 is measured for its slot but not added to the audio
FDB2_ARMS = ["st_near_plain", "int_near"]
E1_AFTER_Q = 2.5
E1_GAP = 6.0
BRIDGE_GAP = 0.4
MEM_TAIL = 4.0

# ----------------------------------------------------------------------------- prefix clips (task pool A3, spoken instruction)
# design/task_pool.md A3: the user says one sentence BEFORE the question, in their own (cloned) voice, then the original fdb
# clip follows: pad -> prefix -> PREFIX_GAP -> Q -> [Moshi answers] -> E. I1 is the Gemini system instruction in the first
# person, I0 a neutral sentence of about the same length (the control for "a prefix at all"). The gap leaves Moshi room to
# acknowledge the sentence (its acknowledgements took 1-3 s in the clarify-once run; 6 s or more it fills with talk), and
# is the same in I1 and I0; the pilot reports "talking at Q" per condition. The second segment keeps the fdb draws (event
# offset and gain) of the same seed, so a clip differs from its fdb_test_v0 twin only by the prefix in front. The clean
# clip (prefix + Q, no event) is shared by the arms of an event under <cond>/clean/<n>/, as in fdb2. metadata.json: the
# event in "timestamps", "prefix" {key, text, on, end, gap_s}, "q2" = the question (so moshi_text_to_fdb_json.py
# --cut_to_q2 and clarify_pilot_check.py cut and check at the question), "segment2_start" = the shift against the twin.
PREFIX_CONDS = {"I1": {"key": "lead_i1", "voice": "same"}, "I0": {"key": "lead_i0", "voice": "same"}}   # defaults without --prefix_conds
PREFIX_GAP = 3.0
BEEP_DEFAULTS = {"before": True, "after": True, "n": 3, "freq_hz": 1000.0, "tone_ms": 150, "gap_ms": 100, "level_db": -3.0, "pad_ms": 300}


def beep_burst(sr: int, n: int, freq_hz: float, tone_ms: float, gap_ms: float, rms: float) -> np.ndarray:
    """n sine tones of tone_ms with gap_ms of silence between them, 5 ms raised-cosine ramps, tone RMS = rms."""
    t = np.arange(int(sr * tone_ms / 1000)) / sr
    tone = np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    ramp = int(0.005 * sr)
    if ramp:
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
        tone[:ramp] *= w
        tone[-ramp:] *= w[::-1]
    tone = tone * (rms / max(1e-9, float(np.sqrt(np.mean(tone ** 2)))))
    gap = np.zeros(int(sr * gap_ms / 1000), np.float32)
    return np.concatenate([x for i in range(n) for x in ([tone] if i == n - 1 else [tone, gap])])


def prefix_audio(src, ev, cfg, rng, user_rms):
    """The prefix of one clip from its condition config: optional beeps, the words (the user's clone per event, or the shared
    'ref' render), optional beeps. Returns (y, text, parts) with parts = {name: [on, end]} relative to the prefix start, or None."""
    voice = cfg.get("voice", "same")
    m = src.tts.get((ev["event_id"], cfg["key"], "same") if voice == "same" else ("shared", cfg["key"], "ref"))
    if not m:
        return None
    speech = trim_silence(load_mono(m["path"]), SR)
    speech = scale_to_rms(speech, SR, user_rms * 10 ** (rng.uniform(-2.0, 1.0) / 20))
    b = cfg.get("beeps")
    if not b:
        return speech, m["text"], {"speech": [0.0, round(len(speech) / SR, 3)]}
    b = {**BEEP_DEFAULTS, **b}
    burst = beep_burst(SR, int(b["n"]), float(b["freq_hz"]), float(b["tone_ms"]), float(b["gap_ms"]), user_rms * 10 ** (float(b["level_db"]) / 20))
    pad = np.zeros(int(SR * float(b["pad_ms"]) / 1000), np.float32)
    pieces, parts, pos = [], {}, 0.0
    for name, y in (("beep_before", burst if b.get("before", True) else None), ("speech", speech), ("beep_after", burst if b.get("after", True) else None)):
        if y is None:
            continue
        if pieces:
            pieces.append(pad)
            pos += len(pad) / SR
        parts[name] = [round(pos, 3), round(pos + len(y) / SR, 3)]
        pieces.append(y)
        pos += len(y) / SR
    return np.concatenate(pieces), m["text"], parts


def lead_audio(src, ev, key, rng, user_rms):
    """A same-voice render (neutral line or a lead_* line), trimmed, dry, at near-field level. (y, text) or None."""
    m = src.tts.get((ev["event_id"], key, "same"))
    if not m:
        return None
    y = trim_silence(load_mono(m["path"]), SR)
    gain_db = rng.uniform(-2.0, 1.0)
    return scale_to_rms(y, SR, user_rms * 10 ** (gain_db / 20)), m["text"]


def build_fdb2_event(ev, row, cond, src, out_dir, n, arms, seed, pad, require_question=True, memq_key="lead_memq"):
    """Writes every clip of one event under <out_dir>/<cond>/: the arms (overlapped input, segment-2 json, metadata),
    the shared clean clip, or the memory clip. Returns the clip rows."""
    e1_key, r_key = FDB2_CONDS[cond]
    s = ev["slot"]
    q_text = fdb_question(ev, row, require_question)
    if q_text is None:
        return []
    x = dialogue_audio(row, build_train_clip.cache)
    b = ev["b"]
    user_rms = active_rms(x[:, b], SR)
    q = x[int(max(0, s["prev_b_start"] - 0.1) * SR): int((s["prev_b_end"] + 0.1) * SR), b]
    rng_lead = seed_for(ev["event_id"], "lead", seed)        # the lead-in levels; the E2 draws keep their own stream
    e1 = lead_audio(src, ev, e1_key, rng_lead, user_rms)
    r = lead_audio(src, ev, r_key, rng_lead, user_rms) if r_key else lead_audio(src, ev, "lead_anyway", rng_lead, user_rms)
    if e1 is None or r is None:
        return []
    q_start, q_end = pad, pad + len(q) / SR
    e1_on = q_end + E1_AFTER_Q
    e1_end = e1_on + len(e1[0]) / SR
    r_on = e1_end + E1_GAP                            # the same silence after E1 in every condition
    r_end = r_on + len(r[0]) / SR
    q2_start = r_end + BRIDGE_GAP                     # the bridge runs straight into the second question
    prefix_len = int(q2_start * SR)
    prefix = np.zeros(prefix_len, np.float32)
    add_at(prefix, q, int(q_start * SR))
    muted = cond in MUTED_E1
    if not muted:
        add_at(prefix, e1[0], int(e1_on * SR))
    add_at(prefix, r[0], int(r_on * SR))
    first = {"q": [round(q_start, 3), round(q_end, 3)], "e1": [round(e1_on, 3), round(e1_end, 3)],
             "e1_key": None if muted else e1_key, "e1_text": "" if muted else e1[1], "e1_muted": muted,
             "r": [round(r_on, 3), round(r_end, 3)], "r_key": r_key or "lead_anyway", "r_text": r[1]}
    words_first = (spread_words(q_text, q_start + 0.1, q_end - 0.1) + ([] if muted else spread_words(e1[1], e1_on, e1_end))
                   + spread_words(r[1], r_on, r_end))
    rows = []
    cdir = out_dir / cond
    if cond in MEM_CONDS:
        mq = lead_audio(src, ev, memq_key, rng_lead, user_rms)
        if mq is None:
            return []
        mq_on = q2_start                                 # the memory question takes the slot of the second question
        mq_end = mq_on + len(mq[0]) / SR
        total = mq_end + MEM_TAIL
        y = np.zeros(int(total * SR), np.float32)
        add_at(y, prefix, 0)
        add_at(y, mq[0], int(mq_on * SR))
        d = cdir / "mem" / str(n)
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / "input.wav", resample(limit_peak(y), SR, FDB_SR), FDB_SR, subtype="PCM_16")
        chunks = words_first + spread_words(mq[1], mq_on, mq_end)
        (d / "input.json").write_text(json.dumps({"text": " ".join(c["text"] for c in chunks), "chunks": chunks}, ensure_ascii=False, indent=2))
        meta = {"cond": cond, "arm": "mem", "event_id": ev["event_id"], "dialogue": row["id"], "assistant_name": ev["assistant_name"],
                "user_name": ev["user_name"], "third_party": ev.get("third_party"), "context_text": q_text, "first_segment": first,
                "memq": [round(mq_on, 3), round(mq_end, 3)], "memq_text": mq[1], "memq_key": memq_key, "timestamps": [round(mq_on, 3), round(mq_end, 3)],
                "pad_s": pad, "word_timestamps": "uniform"}
        (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        return [{"cond": cond, "arm": "mem", "n": n, "event_id": ev["event_id"], "target": "", "t0": round(mq_on, 3), "t1": round(mq_end, 3),
                 "duration": round(total, 3), "q2_start": "", "gain_db": ""}]
    # second segment = the original fdb clip, shifted by q2_start - pad (same rng stream as render_set --format fdb)
    q2_end = q2_start + len(q) / SR
    q2_chunks = spread_words(q_text, q2_start + 0.1, q2_end - 0.1)
    arm_clips, max_total = [], 0.0
    for arm in arms:
        key, voice, fx, target = ARMS[arm]
        rng = seed_for(ev["event_id"], arm, seed)
        sr_ = src.get(ev, key, voice, rng)
        if sr_ is None:
            continue
        y_ev, text, source = sr_
        z, fxp = apply_fx(y_ev, SR, fx, rng)
        gain_db = rng.uniform(-2.0, 1.0) if fx == "near" else rng.uniform(-10.0, -6.0) if fx == "far" else -rng.uniform(0.0, 15.0)
        z = scale_to_rms(z, SR, user_rms * 10 ** (gain_db / 20))
        t0 = q2_end + rng.uniform(2.0, 3.0)
        t1 = t0 + len(z) / SR
        total = t1 + 3.0
        max_total = max(max_total, total)
        arm_clips.append((arm, key, voice, fx, target, z, text, source, gain_db, fxp, t0, t1, total))
    # the shared clean clip: prefix + second question, padded to the longest arm
    clean = np.zeros(int(max_total * SR), np.float32)
    add_at(clean, prefix, 0)
    add_at(clean, q, int(q2_start * SR))
    cd = cdir / "clean" / str(n)
    cd.mkdir(parents=True, exist_ok=True)
    sf.write(cd / "input.wav", resample(limit_peak(clean), SR, FDB_SR), FDB_SR, subtype="PCM_16")
    (cd / "input.json").write_text(json.dumps({"text": q_text, "chunks": q2_chunks}, ensure_ascii=False, indent=2))
    (cd / "metadata.json").write_text(json.dumps({"cond": cond, "arm": "clean", "event_id": ev["event_id"], "first_segment": first,
                                                   "segment2_start": round(q2_start - pad, 3), "q2": [round(q2_start, 3), round(q2_end, 3)],
                                                   "timestamps": [round(q2_start, 3), round(q2_end, 3)]}, ensure_ascii=False, indent=2))
    for arm, key, voice, fx, target, z, text, source, gain_db, fxp, t0, t1, total in arm_clips:
        noisy = np.zeros(int(total * SR), np.float32)
        add_at(noisy, prefix, 0)
        add_at(noisy, q, int(q2_start * SR))
        add_at(noisy, z, int(t0 * SR))
        d = cdir / arm / str(n)
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / "input.wav", resample(limit_peak(noisy), SR, FDB_SR), FDB_SR, subtype="PCM_16")
        link = d / "clean_input.wav"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("..") / ".." / "clean" / str(n) / "input.wav")
        e_chunks = spread_words(text, t0, t1)
        # the judge reads the second segment only; the full transcript stays in full_input.json
        (d / "clean_input.json").write_text(json.dumps({"text": q_text, "chunks": q2_chunks}, ensure_ascii=False, indent=2))
        (d / "input.json").write_text(json.dumps({"text": f"{q_text} {text}", "chunks": q2_chunks + e_chunks}, ensure_ascii=False, indent=2))
        full = words_first + q2_chunks + e_chunks
        (d / "full_input.json").write_text(json.dumps({"text": " ".join(c["text"] for c in full), "chunks": full}, ensure_ascii=False, indent=2))
        meta = {"context_text": q_text, "timestamps": [round(t0, 3), round(t1, 3)], "arm": arm, "key": key, "voice": voice, "fx": fx,
                "expected": target, "event_id": ev["event_id"], "dialogue": row["id"], "assistant_name": ev["assistant_name"],
                "user_name": ev["user_name"], "third_party": ev.get("third_party"), "gain_db": round(gain_db, 2), "fx_params": fxp,
                "source": source, "pad_s": pad, "word_timestamps": "uniform", "current_turn_text": text,
                "cond": cond, "first_segment": first, "segment2_start": round(q2_start - pad, 3), "q2": [round(q2_start, 3), round(q2_end, 3)]}
        (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        rows.append({"cond": cond, "arm": arm, "n": n, "event_id": ev["event_id"], "target": target, "t0": round(t0, 3), "t1": round(t1, 3),
                     "duration": round(total, 3), "q2_start": round(q2_start, 3), "gain_db": round(gain_db, 2)})
    return rows


def build_prefix_event(ev, row, cond, src, out_dir, n, arms, seed, pad, gap, require_question=True, prefix_key=None, cfg=None):
    """Task pool A3: one prefix (beeps, the line in the user's or a reference voice, beeps; synth/configs/prefix_conds.json),
    a gap, then the original fdb clip. Writes the arm clips, the shared clean clip and full_input.json under <out_dir>/<cond>/;
    returns the clip rows. cfg = the condition's config (default PREFIX_CONDS[cond]); prefix_key overrides its render key (for
    a dry run with a line that is already rendered)."""
    s = ev["slot"]
    q_text = fdb_question(ev, row, require_question)
    if q_text is None:
        return []
    x = dialogue_audio(row, build_train_clip.cache)
    b = ev["b"]
    user_rms = active_rms(x[:, b], SR)
    q = x[int(max(0, s["prev_b_start"] - 0.1) * SR): int((s["prev_b_end"] + 0.1) * SR), b]
    cfg = dict(cfg or PREFIX_CONDS[cond])
    if prefix_key:
        cfg["key"] = prefix_key
    pre = prefix_audio(src, ev, cfg, seed_for(ev["event_id"], "prefix", seed), user_rms)
    if pre is None:
        return []
    y_pre, text_pre, parts = pre
    p_on, p_end = pad, pad + len(y_pre) / SR
    q_start = p_end + gap
    q_end = q_start + len(q) / SR
    head = np.zeros(int(q_end * SR), np.float32)          # everything before the event: prefix, gap, question
    add_at(head, y_pre, int(p_on * SR))
    add_at(head, q, int(q_start * SR))
    sp = parts["speech"]
    pre_chunks = spread_words(text_pre, p_on + sp[0], p_on + sp[1])
    q_chunks = spread_words(q_text, q_start + 0.1, q_end - 0.1)
    prefix_meta = {"key": cfg["key"], "voice": cfg.get("voice", "same"), "text": text_pre, "on": round(p_on, 3), "end": round(p_end, 3), "gap_s": gap,
                   "parts": {k: [round(p_on + a, 3), round(p_on + b, 3)] for k, (a, b) in parts.items()}, "beeps": cfg.get("beeps")}
    arm_clips, max_total = [], 0.0
    for arm in arms:
        key, voice, fx, target = ARMS[arm]
        rng = seed_for(ev["event_id"], arm, seed)              # the same stream as --format fdb: same event offset and gain
        sr_ = src.get(ev, key, voice, rng)
        if sr_ is None:
            continue
        y_ev, text, source = sr_
        z, fxp = apply_fx(y_ev, SR, fx, rng)
        gain_db = rng.uniform(-2.0, 1.0) if fx == "near" else rng.uniform(-10.0, -6.0) if fx == "far" else -rng.uniform(0.0, 15.0)
        z = scale_to_rms(z, SR, user_rms * 10 ** (gain_db / 20))
        t0 = q_end + rng.uniform(2.0, 3.0)
        t1 = t0 + len(z) / SR
        total = t1 + 3.0
        max_total = max(max_total, total)
        arm_clips.append((arm, key, voice, fx, target, z, text, source, gain_db, fxp, t0, t1, total))
    if not arm_clips:
        return []
    cdir = out_dir / cond
    clean = np.zeros(int(max_total * SR), np.float32)
    add_at(clean, head, 0)
    cd = cdir / "clean" / str(n)
    cd.mkdir(parents=True, exist_ok=True)
    sf.write(cd / "input.wav", resample(limit_peak(clean), SR, FDB_SR), FDB_SR, subtype="PCM_16")
    (cd / "input.json").write_text(json.dumps({"text": q_text, "chunks": q_chunks}, ensure_ascii=False, indent=2))
    (cd / "full_input.json").write_text(json.dumps({"text": f"{text_pre} {q_text}", "chunks": pre_chunks + q_chunks}, ensure_ascii=False, indent=2))
    (cd / "metadata.json").write_text(json.dumps({"cond": cond, "arm": "clean", "event_id": ev["event_id"], "dialogue": row["id"], "prefix": prefix_meta,
                                                   "segment2_start": round(q_start - pad, 3), "q2": [round(q_start, 3), round(q_end, 3)],
                                                   "timestamps": [round(q_start, 3), round(q_end, 3)], "pad_s": pad}, ensure_ascii=False, indent=2))
    rows = []
    for arm, key, voice, fx, target, z, text, source, gain_db, fxp, t0, t1, total in arm_clips:
        noisy = np.zeros(int(total * SR), np.float32)
        add_at(noisy, head, 0)
        add_at(noisy, z, int(t0 * SR))
        d = cdir / arm / str(n)
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / "input.wav", resample(limit_peak(noisy), SR, FDB_SR), FDB_SR, subtype="PCM_16")
        link = d / "clean_input.wav"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("..") / ".." / "clean" / str(n) / "input.wav")
        e_chunks = spread_words(text, t0, t1)
        # the judge reads from the question on (as for every other run); the prefix words stay in full_input.json
        (d / "clean_input.json").write_text(json.dumps({"text": q_text, "chunks": q_chunks}, ensure_ascii=False, indent=2))
        (d / "input.json").write_text(json.dumps({"text": f"{q_text} {text}", "chunks": q_chunks + e_chunks}, ensure_ascii=False, indent=2))
        full = pre_chunks + q_chunks + e_chunks
        (d / "full_input.json").write_text(json.dumps({"text": " ".join(c["text"] for c in full), "chunks": full}, ensure_ascii=False, indent=2))
        meta = {"context_text": q_text, "timestamps": [round(t0, 3), round(t1, 3)], "arm": arm, "key": key, "voice": voice, "fx": fx,
                "expected": target, "event_id": ev["event_id"], "dialogue": row["id"], "assistant_name": ev["assistant_name"],
                "user_name": ev["user_name"], "third_party": ev.get("third_party"), "gain_db": round(gain_db, 2), "fx_params": fxp,
                "source": source, "pad_s": pad, "word_timestamps": "uniform", "current_turn_text": text,
                "cond": cond, "prefix": prefix_meta, "segment2_start": round(q_start - pad, 3), "q2": [round(q_start, 3), round(q_end, 3)]}
        (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        rows.append({"cond": cond, "arm": arm, "n": n, "event_id": ev["event_id"], "target": target, "t0": round(t0, 3), "t1": round(t1, 3),
                     "duration": round(total, 3), "q2_start": round(q_start, 3), "prefix_end": round(p_end, 3), "gain_db": round(gain_db, 2)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["train", "fdb", "fdb2", "fdbp"], required=True)
    ap.add_argument("--cond", default="Bn", help="fdb2: Bn | Bc | An | Ac | M0 | M1 | P1 (P1 = memory positive control); fdbp: a condition of "
                                                "--prefix_conds (default config: I1 the instruction, I0 the neutral prefix)")
    ap.add_argument("--prefix_conds", default=None, help="fdbp: JSON of prefix conditions (synth/configs/prefix_conds.json: key, voice, text, beeps)")
    ap.add_argument("--prefix_gap", type=float, default=PREFIX_GAP, help="fdbp: seconds between the end of the prefix and the question")
    ap.add_argument("--prefix_key", default=None, help="fdbp: render key used as the prefix instead of the condition's (dry run with an existing line)")
    ap.add_argument("--memq_key", default="lead_memq", help="fdb2 M0 / M1 / P1: which rendered memory question to use")
    ap.add_argument("--mix", default="both", help=f"one of {list(MIXES)} or a comma-separated list of arms")
    ap.add_argument("--events", required=True)
    ap.add_argument("--index", required=True, nargs="+")
    ap.add_argument("--tts", required=True, help="manifest.jsonl from tts_events.py")
    ap.add_argument("--libri", default=None, help="LibriSpeech dev-clean dir (for bkg_libri_far)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_len", type=float, default=60.0, help="train clips: max seconds")
    ap.add_argument("--pad", type=float, default=2.0, help="fdb clips: leading silence before the question")
    ap.add_argument("--max_per_arm", type=int, default=0, help="fdb clips: cap per arm (0 = all)")
    ap.add_argument("--any_prev_turn", action="store_true",
                    help="fdb clips: accept any preceding user turn, not only ones ending with '?'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N events (smoke test)")
    args = ap.parse_args()

    if args.format in ("fdb2", "fdbp") and args.mix == "both":
        args.mix = ",".join(FDB2_ARMS)
    prefix_cfg = None
    if args.format == "fdbp":
        conds = PREFIX_CONDS
        if args.prefix_conds:
            conds = {k: v for k, v in json.loads(Path(args.prefix_conds).read_text(encoding="utf-8")).items() if not k.startswith("_")}
        if args.cond not in conds:
            ap.error(f"--format fdbp: --cond must be one of {list(conds)}")
        prefix_cfg = conds[args.cond]
    elif args.format == "fdb2" and args.cond not in FDB2_CONDS:
        ap.error(f"--format fdb2: --cond must be one of {list(FDB2_CONDS)}")
    arms = MIXES[args.mix] if args.mix in MIXES else args.mix.split(",")
    for a in arms:
        assert a in ARMS, a
    events = [e for e in load_jsonl(args.events) if "event_id" in e]
    if args.limit:
        events = events[:args.limit]
    index = {}  # keyed by (split, id): dialogue ids repeat across Behavior-SD splits (see tts_events.py)
    for p in args.index:
        for r in load_jsonl(p):
            index[(r["split"], r["id"])] = r
    src = EventAudio(args.tts, args.libri)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], {}
    counters = {a: 0 for a in arms}
    if args.format in ("fdb", "fdb2", "fdbp"):
        usable = [ev for ev in events if fdb_question(ev, index[(ev["split"], ev["dialogue"])], not args.any_prev_turn)]
        print(f"{len(usable)} of {len(events)} events have a usable preceding user "
              f"{'turn' if args.any_prev_turn else 'question'}")
        events = usable
    if args.format == "fdb2":
        for i, ev in enumerate(events):
            row = index[(ev["split"], ev["dialogue"])]
            got = build_fdb2_event(ev, row, args.cond, src, out, i + 1, arms, args.seed, args.pad, not args.any_prev_turn, args.memq_key)
            if not got:
                skipped["event"] = skipped.get("event", 0) + 1
            for rec in got:
                counters[rec["arm"]] = counters.get(rec["arm"], 0) + 1
            rows += got
        events = []
    if args.format == "fdbp":
        for i, ev in enumerate(events):
            row = index[(ev["split"], ev["dialogue"])]
            got = build_prefix_event(ev, row, args.cond, src, out, i + 1, arms, args.seed, args.pad, args.prefix_gap,
                                     not args.any_prev_turn, args.prefix_key, prefix_cfg)
            if not got:
                skipped["event"] = skipped.get("event", 0) + 1
            for rec in got:
                counters[rec["arm"]] = counters.get(rec["arm"], 0) + 1
            rows += got
        events = []
    for ev in events:
        row = index[(ev["split"], ev["dialogue"])]
        for arm in arms:
            key, voice, fx, target = ARMS[arm]
            rng = seed_for(ev["event_id"], arm, args.seed)
            s = src.get(ev, key, voice, rng)
            if s is None:
                skipped[arm] = skipped.get(arm, 0) + 1
                continue
            if args.format == "train":
                reply = None
                if target == "yield":
                    r = src.get(ev, "assistant_reply", "asst", rng)
                    reply = (r[0], r[1]) if r else None
                rec = build_train_clip(ev, row, arm, s, reply, out, rng, args.max_len)
            else:
                if args.max_per_arm and counters[arm] >= args.max_per_arm:
                    continue
                rec = build_fdb_clip(ev, row, arm, s, out, counters[arm] + 1, rng, args.pad, not args.any_prev_turn)
            if rec is None:
                skipped[arm] = skipped.get(arm, 0) + 1
                continue
            counters[arm] += 1
            rows.append(rec)
        if len(rows) and len(rows) % 200 < len(arms):
            print(f"  {len(rows)} clips so far", flush=True)

    if args.format == "train":
        with open(out / "train.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"path": r["path"], "duration": r["duration"]}) + "\n")
    with open(out / (f"clips_{args.cond}.csv" if args.format in ("fdb2", "fdbp") else "clips.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["arm"])
        w.writeheader()
        w.writerows(rows)
    hours = sum(r["duration"] for r in rows) / 3600
    print(f"{len(rows)} clips, {hours:.2f} h audio -> {out}")
    for a in counters:
        print(f"  {a:14s} {counters[a]:5d} clips, {skipped.get(a, 0)} skipped")
    if skipped.get("event"):
        print(f"  {skipped['event']} events skipped (no question or missing render)")
    print("RENDER_DONE")


if __name__ == "__main__":
    main()
