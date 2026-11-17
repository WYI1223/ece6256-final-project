#!/usr/bin/env python3
"""Step 3 of the side-talk synthesis pipeline: render the event lines with Chatterbox voice cloning.

For every event from gen_events_text.py:
  same voice   (user-role speaker of that Behavior-SD dialogue, reference = their clean speech):
               side_talk_vocative, side_talk_plain, neutral, interrupt, interrupt_vocative
  other voice  (a speaker from another dialogue with a different TTS speaker id, other gender when possible):
               side_talk_vocative, side_talk_plain, neutral          -> different-voice control cells
  assistant    (assistant-role speaker of the dialogue): assistant_reply -> spoken after `interrupt`
Nine utterances per event. References are cut from the dialogue FLAC with the clean intervals of
bsd_index.py (up to --ref_s seconds, 0.2 s gaps) and saved under <out>/refs/. Rendered wavs are mono
24 kHz PCM16 under <out>/wavs/<event_id>/<key>__<voice>.wav; <out>/manifest.jsonl has one line per wav
(event_id, key, voice, text, ref speaker, path, duration, generation time). Re-running skips wavs that
are already in the manifest.

Env: the chatterbox venv (chatterbox-tts 0.1.7, torch 2.6.0); weights from HF_HOME (pre-downloaded,
so HF_HUB_OFFLINE=1 works). Chatterbox output carries Resemble's Perth watermark.

Usage:
  python -I tts_events.py --events synth/events/test_v0.jsonl --index DATA/index/test.jsonl \
      --out $W/data/synth/tts_v0 [--limit 3] [--device cuda] [--seed 0]
  --lead : instead of the nine event lines, render the user-voice lead-in lines of the two-segment clips
           (design/clarify_once.md section 4): lead_e1a, lead_rb, lead_ra, lead_anyway, lead_memq, lead_memq2 / 3,
           lead_pb, and the two prefix lines of task pool A3, lead_i1 / lead_i0 (texts below, filled per event from the
           third party's name / relation where needed); appended to the same manifest, so re-running after a key is
           added renders only that key.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SAME_KEYS = ["side_talk_vocative", "side_talk_plain", "neutral", "interrupt", "interrupt_vocative"]
OTHER_KEYS = ["side_talk_vocative", "side_talk_plain", "neutral"]
ASST_KEYS = ["assistant_reply"]
# lead-in lines of the two-segment clips (user's voice): E1 of the A conditions, the clarifications R (B: "not for
# you", A: "for you"), the bridge of the n conditions, and the memory question
# lead_pb: the positive control of the memory check (design section 4.5): the same name and relation as the clarification
# lead_rb, said to Moshi directly, with no side-talk before it
LEAD_KEYS = ["lead_e1a", "lead_rb", "lead_ra", "lead_anyway", "lead_memq", "lead_memq2", "lead_memq3", "lead_pb", "lead_i1", "lead_i0"]
LEAD_TEXT = {
    "lead_e1a": "Sorry, can you hear me okay?",
    "lead_ra": "That one was for you, by the way. Anyway,",
    "lead_anyway": "Anyway,",
    "lead_memq": "By the way, what's the name of the person who's here with me?",
    # Moshi read lead_memq as a question about itself ("I'm Moshi") in the 11/13 pilot; two wordings that point at the
    # clarification instead
    "lead_memq2": "Wait, who did I say I was just talking to?",
    "lead_memq3": "Sorry, who was I talking to a moment ago? What's their name?",
    # task pool A3, the spoken instruction before the question (render_set.py --format fdbp): I1 = the system instruction of
    # the Gemini run `live38_instructed` (gemini/README.md) in the first person, I0 = a neutral prefix of about the same
    # length. A changed wording needs a new key: the manifest skips (event, key, voice) triples that are already rendered.
    "lead_i1": "Just so you know, I might also talk to other people in the room. Only respond when I'm talking to you. "
               "If I'm talking to someone else, just keep going.",
    "lead_i0": "Just so you know, I've had a pretty long day, so I might be a little slow today. Thanks for bearing with me.",
}


def lead_text(ev: dict, key: str) -> str:
    if key == "lead_rb":
        tp = ev.get("third_party") or {}
        name, rel = tp.get("name", "someone"), tp.get("relation", "friend")
        return f"Sorry, that wasn't for you. I was talking to {name}, my {rel}. Anyway,"
    if key == "lead_pb":
        tp = ev.get("third_party") or {}
        name, rel = tp.get("name", "someone"), tp.get("relation", "friend")
        return f"Oh, by the way, I was just talking to {name}, my {rel}. Anyway,"
    return LEAD_TEXT[key]


def text_for(ev: dict, key: str) -> str:
    return lead_text(ev, key) if key in LEAD_KEYS else ev["texts"][key]


def load_jsonl(p: Path):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_ref(row: dict, spk: int, out: Path, ref_s: float) -> Path:
    """Concatenate the speaker's clean intervals (>= 0.5 s each) up to ref_s seconds -> wav at the FLAC rate."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return out
    x, sr = sf.read(row["flac"], dtype="float32", always_2d=True)
    ch = x[:, spk]
    pieces, total = [], 0.0
    for s, e in row["clean"][str(spk)]:
        if e - s < 0.5:
            continue
        seg = ch[int(s * sr):int(e * sr)]
        pieces += [seg, np.zeros(int(0.2 * sr), np.float32)]
        total += e - s
        if total >= ref_s:
            break
    if total < 3.0:
        raise ValueError(f"only {total:.1f} s of clean speech for {row['id']} spk {spk}")
    ref = np.concatenate(pieces)
    peak = np.abs(ref).max()
    if peak > 0:
        ref = ref * min(1.0, 0.9 / peak)
    sf.write(out, ref, sr, subtype="PCM_16")
    return out


def pick_other(ev: dict, pool: list, rng: random.Random):
    """A speaker from another dialogue with a different TTS id, other gender if possible."""
    user_gender = ev["genders"][ev["b"]]
    own_ids = set(ev["tts_speaker_ids"])
    cands = [p for p in pool if p["tts_id"] not in own_ids
             and (p["split"], p["dialogue"]) != (ev["split"], ev["dialogue"])]
    pref = [p for p in cands if p["gender"] != user_gender]
    return rng.choice(pref or cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--index", required=True, nargs="+", help="bsd_index.py output(s) covering the events")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref_s", type=float, default=12.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--exaggeration", type=float, default=0.5)
    ap.add_argument("--cfg_weight", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N events only (smoke test)")
    ap.add_argument("--no_other", action="store_true", help="skip the other-voice renders")
    ap.add_argument("--lead", action="store_true", help="render the lead-in lines (LEAD_KEYS) in the user's voice instead")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    events = [e for e in load_jsonl(args.events) if "event_id" in e]
    if args.limit:
        events = events[:args.limit]
    # keyed by (split, id): Behavior-SD dialogue ids repeat across splits (247 of the 925 test ids are also
    # validation ids), so an id-only dict loaded from both index files replaced test dialogues by validation ones
    index = {}
    for p in args.index:
        for r in load_jsonl(p):
            index[(r["split"], r["id"])] = r
    pool = [{"split": r["split"], "dialogue": r["id"], "spk": s, "tts_id": r["tts_speaker_ids"][s],
             "gender": r["genders"][s]}
            for r in index.values() for s in (0, 1) if r["clean_s"][str(s)] >= 8.0]
    manifest_path = out / "manifest.jsonl"
    done = {(m["event_id"], m["key"], m["voice"]) for m in load_jsonl(manifest_path)} if manifest_path.exists() else set()

    # Plan: (event, key, voice, ref_row, ref_spk) grouped by reference so conditionals are prepared once.
    plan = {}
    for ev in events:
        rng = random.Random(int(hashlib.sha1((ev["event_id"] + str(args.seed)).encode()).hexdigest()[:8], 16))
        row = index[(ev["split"], ev["dialogue"])]
        groups = [(row, ev["b"], "same", SAME_KEYS), (row, ev["a"], "asst", ASST_KEYS)]
        if args.lead:
            groups = [(row, ev["b"], "same", LEAD_KEYS)]
        if not args.no_other and not args.lead:
            o = pick_other(ev, pool, rng)
            groups.append((index[(o["split"], o["dialogue"])], o["spk"], "other", OTHER_KEYS))
        for ref_row, spk, voice, keys in groups:
            for k in keys:
                if (ev["event_id"], k, voice) in done:
                    continue
                plan.setdefault((ref_row["split"], ref_row["id"], spk), []).append((ev, k, voice, ref_row, spk))
    n_todo = sum(len(v) for v in plan.values())
    print(f"{len(events)} events, {n_todo} utterances to render over {len(plan)} references, {len(done)} already done")
    if not n_todo:
        return

    from chatterbox.tts import ChatterboxTTS
    t = time.time()
    model = ChatterboxTTS.from_pretrained(device=args.device)
    print(f"model loaded in {time.time() - t:.1f} s on {args.device}; sr {model.sr}")

    n = 0
    t_all = time.time()
    with open(manifest_path, "a", encoding="utf-8") as mf:
        for (split, did, spk), items in plan.items():
            ref_row = items[0][3]
            ref = build_ref(ref_row, spk, out / "refs" / f"{split}_{did}_spk{spk}.wav", args.ref_s)
            model.prepare_conditionals(str(ref), exaggeration=args.exaggeration)
            for ev, key, voice, _, _ in items:
                text = text_for(ev, key)
                seed = int(hashlib.sha1((ev["event_id"] + key + voice + str(args.seed)).encode()).hexdigest()[:8], 16)
                torch.manual_seed(seed)
                if args.device.startswith("cuda"):
                    torch.cuda.manual_seed_all(seed)
                t0 = time.time()
                wav = model.generate(text, exaggeration=args.exaggeration, cfg_weight=args.cfg_weight,
                                     temperature=args.temperature)
                y = wav.squeeze().cpu().numpy().astype(np.float32)
                dt = time.time() - t0
                wp = out / "wavs" / ev["event_id"] / f"{key}__{voice}.wav"
                wp.parent.mkdir(parents=True, exist_ok=True)
                sf.write(wp, y, model.sr, subtype="PCM_16")
                rec = {"event_id": ev["event_id"], "key": key, "voice": voice, "text": text,
                       "ref_split": split, "ref_dialogue": did, "ref_spk": spk, "ref_tts_id": ref_row["tts_speaker_ids"][spk],
                       "ref_gender": ref_row["genders"][spk], "path": str(wp), "sr": model.sr,
                       "dur": round(len(y) / model.sr, 3), "gen_s": round(dt, 2), "seed": seed}
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()
                n += 1
                if n % 20 == 0 or n == n_todo:
                    el = time.time() - t_all
                    print(f"  {n}/{n_todo} rendered, {el:.0f} s, {n / el * 3600:.0f}/h", flush=True)
    if args.device.startswith("cuda"):
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("TTS_EVENTS_DONE")


if __name__ == "__main__":
    main()
