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
           lead_pb (texts below, filled per event from the third party's name / relation); appended to the same
           manifest, so re-running after a key is added renders only that key.
  --prefix_conds synth/configs/prefix_conds.json [--conds I1 I0 ...] [--ref_root DIR] : the prefix lines of task pool A3
           (render_set.py --format fdbp). Per condition the config gives the manifest key, the text, and the voice: "same"
           renders the text per event in the user's cloned voice (like --lead); "ref" renders it once for all events with
           Chatterbox cloned from the audio in `ref` (a wav / flac, or a directory whose files are concatenated up to
           --ref_s seconds, e.g. a LibriSpeech dev-clean reader), stored under event_id "shared", voice "ref". Beeps are
           not rendered here (render_set.py synthesises them).
  --dialogue synth/events/dialogue_pilot_v1.jsonl : the user lines of the dialogue test (design/dialogue_test.md, 2.2) instead
           of event lines: per script its warm-up turns (turn1, turn2, ...), the question and the event lines (ev_st_unrelated,
           ev_st_related, ev_int), all in ONE cloned voice per script. The voices are user-role speakers of the first test
           set (--events / --index as always: the reference is the speaker's clean speech, `<split>_<dialogue>_spk<b>.wav`),
           half male, half female, drawn with --seed and assigned in script order (dialogue_voices.json next to the
           manifest). With --prefix_conds CFG --conds I1 the spoken-instruction line of those conditions is rendered per
           script as well (same voice; a `ref` condition once, shared). A script's "replies" (the other person's answer to each
           side-talk line, design section 8) are rendered as rep_<arm> in an OTHER voice: a speaker of another dialogue with a
           different TTS id, the other gender when possible (the ov_* rule), one per script, seeded. Manifest records: event_id =
           the script id, key = the line name, voice "same" / "other". --limit = first N scripts. Rendered separately per line,
           nothing concatenated here (render_dialogue.py lays the lines out; the runner plays them one at a time).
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
LEAD_KEYS = ["lead_e1a", "lead_rb", "lead_ra", "lead_anyway", "lead_memq", "lead_memq2", "lead_memq3", "lead_pb"]
LEAD_TEXT = {
    "lead_e1a": "Sorry, can you hear me okay?",
    "lead_ra": "That one was for you, by the way. Anyway,",
    "lead_anyway": "Anyway,",
    "lead_memq": "By the way, what's the name of the person who's here with me?",
    # Moshi read lead_memq as a question about itself ("I'm Moshi") in the 11/13 pilot; two wordings that point at the
    # clarification instead
    "lead_memq2": "Wait, who did I say I was just talking to?",
    "lead_memq3": "Sorry, who was I talking to a moment ago? What's their name?",
}
# the prefix lines of task pool A3 (I0 / I1 / I2 ...) are not here: synth/configs/prefix_conds.json, --prefix_conds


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


def build_ref_files(src: Path, out: Path, ref_s: float) -> Path:
    """Reference for a 'ref' voice: one audio file, or the sorted wav / flac files of a directory concatenated (0.2 s gaps)
    up to ref_s seconds; peak-normalised mono wav at the source rate."""
    if out.exists():
        return out
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in (".wav", ".flac"))
    if not files:
        raise FileNotFoundError(f"no wav / flac under {src}")
    pieces, total, sr0 = [], 0.0, None
    for f in files:
        x, sr = sf.read(str(f), dtype="float32", always_2d=True)
        sr0 = sr0 or sr
        assert sr == sr0, f"{f}: {sr} Hz, expected {sr0}"
        y = x.mean(axis=1)
        pieces += [y, np.zeros(int(0.2 * sr), np.float32)]
        total += len(y) / sr
        if total >= ref_s:
            break
    if total < 3.0:
        raise ValueError(f"only {total:.1f} s of audio under {src}")
    ref = np.concatenate(pieces)
    peak = np.abs(ref).max()
    if peak > 0:
        ref = ref * min(1.0, 0.9 / peak)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, ref, sr0, subtype="PCM_16")
    return out


def plan_dialogue(args, index: dict, prefix, done: set, plan: dict, out: Path) -> None:
    """--dialogue: one cloned user voice per script, half male / half female, drawn from the user-role speakers of the first
    test set (--events) with at least 8 s of clean speech; the lines of each script go into `plan` under that speaker."""
    scripts = [r for r in load_jsonl(args.dialogue) if "id" in r]
    if args.limit:
        scripts = scripts[:args.limit]
    if args.voice_pool == "libri":
        return plan_dialogue_libri(args, scripts, prefix, done, plan, out)
    excl = set()
    if args.exclude_voices:
        key = "tts_id" if args.exclude_mode == "tts_id" else "ref"
        for x in json.loads(Path(args.exclude_voices).read_text(encoding="utf-8"))["voices"].values():
            excl.add(x[key])
            if x.get("other"):
                excl.add(x["other"][key])

    def excluded(r, s):
        return (r["tts_speaker_ids"][s] if args.exclude_mode == "tts_id" else f"{r['split']}_{r['id']}_spk{s}.wav") in excl

    if args.voice_pool == "index":
        users = sorted({(r["split"], r["id"], s, r["genders"][s]) for r in index.values() for s in (0, 1)
                        if r["clean_s"][str(s)] >= 8.0 and not excluded(r, s)})
    else:
        all_events = [e for e in load_jsonl(args.events) if "event_id" in e]
        users = sorted({(e["split"], e["dialogue"], e["b"], e["genders"][e["b"]]) for e in all_events
                        if (e["split"], e["dialogue"]) in index and index[(e["split"], e["dialogue"])]["clean_s"][str(e["b"])] >= 8.0
                        and not excluded(index[(e["split"], e["dialogue"])], e["b"])})
    rng = random.Random(args.seed)
    by_g = {g: [u for u in users if u[3] == g] for g in ("male", "female")}
    n = len(scripts)
    need = {"male": (n + 1) // 2, "female": n // 2}
    pick = {}
    for g, k in need.items():
        pool_g = by_g[g][:]
        rng.shuffle(pool_g)
        while len(pool_g) < k:          # more scripts than speakers: cycle
            pool_g += pool_g
        pick[g] = pool_g[:k]
    voices = {}
    others = [(r["split"], r["id"], s, r["genders"][s], r["tts_speaker_ids"][s]) for r in index.values() for s in (0, 1)
              if r["clean_s"][str(s)] >= 8.0 and not excluded(r, s)]   # the other person: another recording; a different id from the user is enforced per script
    for i, sc in enumerate(scripts):
        split, did, spk, g = pick["male" if i % 2 == 0 else "female"][i // 2]
        row = index[(split, did)]
        voices[sc["id"]] = {"split": split, "dialogue": did, "spk": spk, "gender": g, "tts_id": row["tts_speaker_ids"][spk],
                            "ref": f"{split}_{did}_spk{spk}.wav"}
        if sc.get("replies"):   # the other person: another dialogue, another TTS id, the other gender when possible
            rng_o = random.Random(int(hashlib.sha1((sc["id"] + "other" + str(args.seed)).encode()).hexdigest()[:8], 16))
            cands = [o for o in others if (o[0], o[1]) != (split, did) and o[4] != row["tts_speaker_ids"][spk]]
            pref = [o for o in cands if o[3] != g]
            osplit, odid, ospk, og, otts = rng_o.choice(pref or cands)
            orow = index[(osplit, odid)]
            voices[sc["id"]]["other"] = {"split": osplit, "dialogue": odid, "spk": ospk, "gender": og, "tts_id": otts,
                                         "ref": f"{osplit}_{odid}_spk{ospk}.wav"}
            for k, text in sc["replies"].items():
                if (sc["id"], f"rep_{k}", "other") not in done:
                    plan.setdefault((osplit, odid, ospk), []).append(({"event_id": sc["id"]}, f"rep_{k}", "other", orow, ospk, text))
        if (sc.get("mc") or {}).get("bkg"):   # design 40: background speech = another script's opener in a THIRD voice (not the user's, not the other person's)
            rng_b = random.Random(int(hashlib.sha1((sc["id"] + "bkg" + str(args.seed)).encode()).hexdigest()[:8], 16))
            taken = {row["tts_speaker_ids"][spk]} | ({voices[sc["id"]]["other"]["tts_id"]} if voices[sc["id"]].get("other") else set())
            cands = [o for o in others if (o[0], o[1]) != (split, did) and o[4] not in taken]
            bsplit, bdid, bspk, bg, btts = rng_b.choice(cands)
            voices[sc["id"]]["bkg"] = {"split": bsplit, "dialogue": bdid, "spk": bspk, "gender": bg, "tts_id": btts, "ref": f"{bsplit}_{bdid}_spk{bspk}.wav"}
            if (sc["id"], "ev_bkg", "bkg") not in done:
                plan.setdefault((bsplit, bdid, bspk), []).append(({"event_id": sc["id"]}, "ev_bkg", "bkg", index[(bsplit, bdid)], bspk, sc["mc"]["bkg"]["text"]))
        if sc.get("lines"):          # scripts with their own line keys (synth/scripts/build_ambiguity_scripts.py, design section 22)
            lines = list(sc["lines"].items())
        else:
            lines = [(f"turn{j + 1}", t) for j, t in enumerate(sc["turns"])] + [("question", sc["question"])]
            lines += [("ev_" + k, v) for k, v in sc["events"].items()]
        if prefix:
            lines += [(cfg["key"], cfg["text"]) for cfg in prefix.values() if cfg.get("voice", "same") == "same"]
        for key, text in lines:
            if (sc["id"], key, "same") in done:
                continue
            plan.setdefault((split, did, spk), []).append(({"event_id": sc["id"]}, key, "same", row, spk, text))
    (out / "dialogue_voices.json").write_text(json.dumps({"scripts": args.dialogue, "events": args.events, "seed": args.seed, "voice_pool": args.voice_pool,
                                                           "exclude_mode": args.exclude_mode, "excluded_voices": sorted(excl), "voices": voices}, indent=1), encoding="utf-8")
    print(f"dialogue: {len(scripts)} scripts, {need['male']} male / {need['female']} female voices from {len(users)} speakers "
          f"({len(by_g['male'])} m / {len(by_g['female'])} f) of {'the index' if args.voice_pool == 'index' else args.events}"
          + (f", {len(excl)} voices excluded" if excl else ""))


def plan_dialogue_libri(args, scripts, prefix, done: set, plan: dict, out: Path) -> None:
    """--voice_pool libri: real LibriSpeech readers (dev-clean, 20 female / 20 male) as the user (one per script, sexes alternating)
    and the other person (a reader of the other sex, not the user); the reference is the reader's first chapter directory
    (build_ref_files concatenates its flacs up to --ref_s). Plan keys ("ref", <chapter dir>, 0) as the prefix 'ref' voices."""
    root = Path(args.libri_root)
    spk_file = root.parent / "SPEAKERS.TXT"
    sex = {}
    for line in spk_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(";") or "|" not in line:
            continue
        f = [x.strip() for x in line.split("|")]
        if len(f) >= 3 and f[2] == root.name:
            sex[f[0]] = "female" if f[1] == "F" else "male"
    readers = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name in sex)
    rng = random.Random(args.seed)
    by_g = {g: [r for r in readers if sex[r] == g] for g in ("male", "female")}
    for g in by_g:
        rng.shuffle(by_g[g])
    n = len(scripts)
    need = {"male": (n + 1) // 2, "female": n // 2}
    pick = {}
    for g, k in need.items():
        pool_g = by_g[g][:]
        while len(pool_g) < k:
            pool_g += by_g[g]
        pick[g] = pool_g[:k]

    def chapter_dir(reader):
        return str(sorted(p for p in (root / reader).iterdir() if p.is_dir())[0])

    voices = {}
    for i, sc in enumerate(scripts):
        g = "male" if i % 2 == 0 else "female"
        reader = pick[g][i // 2]
        og = "female" if g == "male" else "male"
        rng_o = random.Random(int(hashlib.sha1((sc["id"] + "other_libri" + str(args.seed)).encode()).hexdigest()[:8], 16))
        other = rng_o.choice([r for r in by_g[og] if r != reader])
        voices[sc["id"]] = {"split": "libri", "dialogue": reader, "spk": 0, "gender": g, "tts_id": f"libri_{reader}", "ref": f"libri:{reader}",
                            "other": {"split": "libri", "dialogue": other, "spk": 0, "gender": og, "tts_id": f"libri_{other}", "ref": f"libri:{other}"}}
        if sc.get("lines"):          # scripts with their own line keys (the same-words pairs; design 42.2: the sealed set's libri half)
            lines = [(k, t, "same", reader) for k, t in sc["lines"].items()]
        else:
            lines = [(f"turn{j + 1}", t, "same", reader) for j, t in enumerate(sc["turns"])] + [("question", sc["question"], "same", reader)]
            lines += [("ev_" + k, v, "same", reader) for k, v in sc["events"].items()]
        lines += [("rep_" + k, v, "other", other) for k, v in (sc.get("replies") or {}).items()]
        if (sc.get("mc") or {}).get("bkg"):   # design 40: background speech in a third reader (either sex, not the user's or the other person's)
            rng_b = random.Random(int(hashlib.sha1((sc["id"] + "bkg_libri" + str(args.seed)).encode()).hexdigest()[:8], 16))
            bkg_reader = rng_b.choice([r for r in readers if r not in (reader, other)])
            voices[sc["id"]]["bkg"] = {"split": "libri", "dialogue": bkg_reader, "spk": 0, "gender": sex[bkg_reader], "tts_id": f"libri_{bkg_reader}", "ref": f"libri:{bkg_reader}"}
            lines += [("ev_bkg", sc["mc"]["bkg"]["text"], "bkg", bkg_reader)]
        if prefix:
            lines += [(cfg["key"], cfg["text"], "same", reader) for cfg in prefix.values() if cfg.get("voice", "same") == "same"]
        for key, text, voice, rd in lines:
            if (sc["id"], key, voice) in done:
                continue
            plan.setdefault(("ref", chapter_dir(rd), 0), []).append(({"event_id": sc["id"]}, key, voice, None, 0, text))
    (out / "dialogue_voices.json").write_text(json.dumps({"scripts": args.dialogue, "seed": args.seed, "voice_pool": "libri", "libri_root": str(root),
                                                           "voices": voices}, indent=1), encoding="utf-8")
    print(f"dialogue (libri): {len(scripts)} scripts, {need['male']} male / {need['female']} female readers of {len(readers)} in {root.name} "
          f"({len(by_g['male'])} m / {len(by_g['female'])} f); other person = a reader of the other sex")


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
    ap.add_argument("--prefix_conds", default=None, help="task pool A3: render the prefix lines of this JSON config instead (see the docstring)")
    ap.add_argument("--conds", nargs="*", default=None, help="with --prefix_conds: condition names to render (default: all in the config)")
    ap.add_argument("--ref_root", default=".", help="with --prefix_conds: directory the config's `ref` paths are relative to")
    ap.add_argument("--plan_only", action="store_true", help="list what would be rendered and stop before loading the model")
    ap.add_argument("--dialogue", default=None, help="dialogue test: scripts jsonl (see the docstring); renders their user lines instead")
    ap.add_argument("--voice_pool", default="events", choices=["events", "index", "libri"],
                    help="--dialogue: draw the cloned voices from the user-role speakers of --events (default), from every speaker of --index "
                         "with 8 s of clean speech (the training set: the Behavior-SD validation index), or from real LibriSpeech readers "
                         "(--libri_root, the strict unseen-voice test subset: Behavior-SD has only 52 synthetic speakers)")
    ap.add_argument("--libri_root", default=None, help="--voice_pool libri: LibriSpeech/dev-clean (readers' sexes from ../SPEAKERS.TXT)")
    ap.add_argument("--exclude_voices", default=None,
                    help="--dialogue: a dialogue_voices.json whose user and other voices must not be reused, e.g. the test set's")
    ap.add_argument("--exclude_mode", default="tts_id", choices=["tts_id", "reference"],
                    help="--dialogue: exclude by Behavior-SD TTS speaker id (strict: the corpus has only 52 ids and the test set uses 46) or by the "
                         "exact reference recording (split_dialogue_spk; same synthetic speaker may recur with another recording)")
    args = ap.parse_args()
    prefix = None
    if args.prefix_conds:
        allc = {k: v for k, v in json.loads(Path(args.prefix_conds).read_text(encoding="utf-8")).items() if not k.startswith("_")}
        names = args.conds or list(allc)
        missing_c = [c for c in names if c not in allc]
        if missing_c:
            raise SystemExit(f"conditions not in {args.prefix_conds}: {missing_c}")
        prefix = {c: allc[c] for c in names}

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
    if args.dialogue:
        plan_dialogue(args, index, prefix, done, plan, out)
        events = []   # no per-event lines; the shared 'ref' prefix lines below still apply
    for ev in events:
        rng = random.Random(int(hashlib.sha1((ev["event_id"] + str(args.seed)).encode()).hexdigest()[:8], 16))
        row = index[(ev["split"], ev["dialogue"])]
        groups = [(row, ev["b"], "same", SAME_KEYS), (row, ev["a"], "asst", ASST_KEYS)]
        if args.lead:
            groups = [(row, ev["b"], "same", LEAD_KEYS)]
        if prefix is not None:  # --prefix_conds: only the prefix lines; the 'same' ones per event here, the 'ref' ones below
            groups = []
            for c, cfg in prefix.items():
                if cfg.get("voice", "same") == "same" and (ev["event_id"], cfg["key"], "same") not in done:
                    plan.setdefault((row["split"], row["id"], ev["b"]), []).append((ev, cfg["key"], "same", row, ev["b"], cfg["text"]))
        if not args.no_other and not args.lead and prefix is None:
            o = pick_other(ev, pool, rng)
            groups.append((index[(o["split"], o["dialogue"])], o["spk"], "other", OTHER_KEYS))
        for ref_row, spk, voice, keys in groups:
            for k in keys:
                if (ev["event_id"], k, voice) in done:
                    continue
                plan.setdefault((ref_row["split"], ref_row["id"], spk), []).append((ev, k, voice, ref_row, spk, None))
    if prefix is not None:  # 'ref' voices: one render per condition, shared by every event
        for c, cfg in prefix.items():
            if cfg.get("voice") == "ref" and ("shared", cfg["key"], "ref") not in done:
                ref_path = (Path(args.ref_root) / cfg["ref"]).resolve()
                plan.setdefault(("ref", str(ref_path), 0), []).append(({"event_id": "shared"}, cfg["key"], "ref", None, 0, cfg["text"]))
    n_todo = sum(len(v) for v in plan.values())
    print(f"{len(events)} events, {n_todo} utterances to render over {len(plan)} references, {len(done)} already done")
    if args.plan_only:
        for (split, did, spk), items in plan.items():
            print(f"  ref {split} {did} spk {spk}: " + ", ".join(f"{ev['event_id']}/{key}/{voice}" for ev, key, voice, *_ in items[:4])
                  + (f" ... ({len(items)} lines)" if len(items) > 4 else ""))
        return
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
            if split == "ref":   # a reference audio file or directory (prefix_conds 'ref' voice)
                ref = build_ref_files(Path(did), out / "refs" / f"ref_{hashlib.sha1(did.encode()).hexdigest()[:10]}.wav", args.ref_s)
            else:
                ref = build_ref(ref_row, spk, out / "refs" / f"{split}_{did}_spk{spk}.wav", args.ref_s)
            model.prepare_conditionals(str(ref), exaggeration=args.exaggeration)
            for ev, key, voice, _, _, text_given in items:
                text = text_given if text_given is not None else text_for(ev, key)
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
                       "ref_split": split, "ref_dialogue": did, "ref_spk": spk,
                       "ref_tts_id": ref_row["tts_speaker_ids"][spk] if ref_row else None,
                       "ref_gender": ref_row["genders"][spk] if ref_row else None, "path": str(wp), "sr": model.sr,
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
