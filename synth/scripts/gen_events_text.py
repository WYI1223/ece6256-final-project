#!/usr/bin/env python3
"""Step 2 of the side-talk synthesis pipeline: an LLM writes the event lines for each insertion slot.

Reads the Behavior-SD index from bsd_index.py, picks dialogues and slots (seeded), and asks an
OpenAI-compatible chat API (DeepSeek by default, like pilot_B) for six lines per slot:
  side_talk_vocative, side_talk_plain  -> same-voice side-talk (lexical cue with / without a vocative)
  neutral                              -> content-neutral line (acoustic cue only when rendered far-field)
  interrupt, interrupt_vocative        -> genuine interruptions addressed to the assistant
  assistant_reply                      -> what the assistant says after `interrupt` (rendered in its voice)
The system prompt is stored verbatim in ../prompts/events_v0.txt and copied into the output header.

Slot selection: dialogues whose user-role speaker has >= --min_user_clean s of clean speech (voice-clone
reference) and whose assistant-role speaker has >= --min_asst_clean s; one role assignment per dialogue
(seeded), up to --slots_per_dialogue slots, slots with a preceding user utterance first (those can also
become FDB-style test clips). The event onset is placed at a seeded fraction of the assistant utterance
(--onset_lo..--onset_hi), and the words said before that point are shown to the LLM.

Key handling: the API key is read from the environment (OPENAI_API_KEY) or from --env_file (KEY=VALUE
lines; default pilot_B/conformbench/.env, which is git-ignored). It is never printed or written out.

Usage:
  python gen_events_text.py --index DATA/index/test.jsonl --out synth/events/test_v0.jsonl \
      --n_dialogues 300 --slots_per_dialogue 2 --seed 0 [--model deepseek-flash] [--workers 8] [--limit 5]
Output: JSONL, one line per slot (event_id, dialogue, roles, slot times, onset, third party, texts,
model, prompt sha1); a header line with key "_meta". Re-running skips event_ids already present.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT_FILE = HERE.parent / "prompts" / "events_v0.txt"
DEFAULT_ENV = HERE.parent.parent / "pilot_B" / "conformbench" / ".env"

THIRD_PARTIES = [
    ("Tom", "roommate"), ("Maria", "sister"), ("Dad", "father"), ("Mom", "mother"), ("Alex", "partner"),
    ("Sam", "roommate"), ("Jordan", "brother"), ("Priya", "housemate"), ("Omar", "neighbour who dropped by"),
    ("Grandma", "grandmother"), ("Lily", "daughter, eight years old"), ("Max", "son, ten years old"),
    ("Chen", "coworker in the same room"), ("Nina", "wife"), ("Luis", "husband"), ("Aunt Rosa", "aunt"),
    ("Jake", "friend visiting"), ("Emma", "flatmate"), ("Noah", "cousin"), ("Zoe", "sister"),
]

# Topic hints, sampled per slot, so the side-talk and neutral lines do not collapse onto one household scene.
SIDE_TOPICS = [
    "the dishwasher", "the dog", "the TV volume", "the car keys", "homework", "the thermostat",
    "a package at the door", "dinner plans", "an open window", "a phone charger", "the laundry", "the trash",
    "a cup of coffee", "someone's shoes", "the printer", "the front door", "the baby", "the cat", "groceries",
    "the garden hose", "a light left on", "the remote control", "a phone that is ringing", "the oven",
    "a towel", "parking the car", "the kids' bedtime", "a spill on the floor", "the mail", "the bike in the hallway",
]
NEUTRAL_TOPICS = [
    "the weather outside", "traffic noise from the street", "how late it already is", "the light in the room",
    "a smell from the kitchen", "birds outside", "how cold the room is", "the sunset", "rain starting",
    "a siren passing by", "how quiet the house is", "the wind picking up", "the heating clicking on",
    "the afternoon dragging on", "a plane overhead", "the neighbours' music", "dust in the sunlight",
    "the clock on the wall", "how warm it got today", "the coffee smell",
]


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def chat(base_url: str, key: str, model: str, system: str, user: str, temperature: float, timeout=90) -> str:
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature, "response_format": {"type": "json_object"}}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read().decode())
            return out["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            body = e.read(300).decode(errors="replace") if hasattr(e, "read") else ""
            last = f"HTTP {e.code}: {body}"
            if e.code in (400, 401, 402, 403, 404):  # not transient: bad request, key, balance, model
                break
            time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"API failed: {last}")


def prev_user_text(r, s):
    """Text of the user utterance that precedes the slot (None if the slot has none)."""
    if s.get("prev_b_utt") is None:
        return None
    return next((u["text"].strip() for u in r["utterances"] if u["idx"] == s["prev_b_utt"]), None)


def pick_slots(rows, n_dialogues, per_dialogue, min_user_clean, min_asst_clean, rng, require_question=False):
    """One (dialogue, slots) pair per eligible dialogue, shuffled, the first n_dialogues kept. With require_question only
    slots whose preceding user utterance ends with "?" are eligible: that is what render_set.py --format fdb needs, so a
    test set should be generated with it (the validation set was not, and only 39 of its 203 events had a question)."""
    chosen = []
    for r in rows:
        cands = [s for s in r["slots"]
                 if r["clean_s"][str(s["b"])] >= min_user_clean and r["clean_s"][str(s["a"])] >= min_asst_clean
                 and (not require_question or (prev_user_text(r, s) or "").endswith("?"))]
        if not cands:
            continue
        roles = sorted({(s["a"], s["b"]) for s in cands})
        a, b = rng.choice(roles)
        cands = [s for s in cands if (s["a"], s["b"]) == (a, b)]
        rng.shuffle(cands)
        cands.sort(key=lambda s: s["prev_b_utt"] is None)  # slots with a preceding user utterance first
        chosen.append((r, cands[:per_dialogue]))
    rng.shuffle(chosen)
    return chosen[:n_dialogues]


def words_before(text: str, frac: float) -> str:
    w = text.split()
    k = max(1, min(len(w) - 1, int(round(frac * len(w)))))
    return " ".join(w[:k])


def build_user_msg(r, s, onset_frac, third, hints):
    a, b = s["a"], s["b"]
    hist = [u for u in r["utterances"] if u["start"] < s["start"]][-6:]
    msg = {
        "narrative": r["narrative"],
        "assistant_name": r["speakers"][a],
        "user_name": r["speakers"][b],
        "third_party": {"name": third[0], "relation": third[1]},
        "topic_hint_for_side_talk": hints[0],
        "topic_hint_for_neutral": hints[1],
        "dialogue_so_far": [f"{r['speakers'][u['spk']]}: {u['text']}" for u in hist],
        "assistant_current_utterance": next(u["text"] for u in r["utterances"] if u["idx"] == s["utt"]),
    }
    msg["assistant_words_before_event"] = words_before(msg["assistant_current_utterance"], onset_frac)
    return json.dumps(msg, ensure_ascii=False, indent=1)


KEYS = ["side_talk_vocative", "side_talk_plain", "neutral", "interrupt", "interrupt_vocative", "assistant_reply"]


def clean_line(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip().strip('"').strip("“”")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_dialogues", type=int, default=300)
    ap.add_argument("--slots_per_dialogue", type=int, default=2)
    ap.add_argument("--min_user_clean", type=float, default=8.0)
    ap.add_argument("--min_asst_clean", type=float, default=6.0)
    ap.add_argument("--onset_lo", type=float, default=0.3)
    ap.add_argument("--onset_hi", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env_file", default=str(DEFAULT_ENV))
    ap.add_argument("--model", default=None, help="default: $OPENAI_MODEL or deepseek-flash")
    ap.add_argument("--base_url", default=None, help="default: $OPENAI_BASE_URL or https://api.deepseek.com")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N slots (smoke test)")
    ap.add_argument("--require_question", action="store_true",
                    help="only slots whose preceding user utterance ends with '?' (needed for FDB-format clips)")
    args = ap.parse_args()

    load_env_file(Path(args.env_file))
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("no OPENAI_API_KEY in environment or env file")
    model = args.model or os.environ.get("OPENAI_MODEL") or "deepseek-flash"
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.deepseek.com"
    system = PROMPT_FILE.read_text(encoding="utf-8")
    prompt_sha = hashlib.sha1(system.encode()).hexdigest()[:10]

    rows = []
    for p in args.index:
        rows += [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    chosen = pick_slots(rows, args.n_dialogues, args.slots_per_dialogue, args.min_user_clean,
                        args.min_asst_clean, rng, require_question=args.require_question)
    jobs = []
    for r, slots in chosen:
        for s in slots:
            onset = round(rng.uniform(args.onset_lo, args.onset_hi), 3)
            third = rng.choice(THIRD_PARTIES)
            hints = (rng.choice(SIDE_TOPICS), rng.choice(NEUTRAL_TOPICS))
            eid = f"{r['split']}_{r['id']}_u{s['utt']}"
            jobs.append((eid, r, s, onset, third, hints))
    if args.limit:
        jobs = jobs[:args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                if "event_id" in d:
                    done.add(d["event_id"])
    else:
        with open(out, "w", encoding="utf-8") as f:
            f.write(json.dumps({"_meta": {"model": model, "base_url": base_url, "prompt_file": PROMPT_FILE.name,
                                          "prompt_sha1": prompt_sha, "seed": args.seed,
                                          "n_dialogues": args.n_dialogues, "slots_per_dialogue": args.slots_per_dialogue,
                                          "require_question": args.require_question,
                                          "temperature": args.temperature, "third_parties": THIRD_PARTIES}}) + "\n")
    todo = [j for j in jobs if j[0] not in done]
    print(f"{len(rows)} dialogues indexed, {len(chosen)} chosen, {len(jobs)} slots, {len(todo)} to do, model {model}")

    lock = threading.Lock()
    n_ok = n_fail = 0

    def work(job):
        eid, r, s, onset, third, hints = job
        user_msg = build_user_msg(r, s, onset, third, hints)
        raw = chat(base_url, key, model, system, user_msg, args.temperature)
        d = json.loads(raw)
        texts = {k: clean_line(d.get(k, "")) for k in KEYS}
        if any(not texts[k] for k in KEYS):
            raise ValueError(f"missing keys in response: {[k for k in KEYS if not texts[k]]}")
        return {"event_id": eid, "split": r["split"], "dialogue": r["id"], "flac": r["flac"], "a": s["a"], "b": s["b"],
                "assistant_name": r["speakers"][s["a"]], "user_name": r["speakers"][s["b"]],
                "genders": r["genders"], "tts_speaker_ids": r["tts_speaker_ids"],
                "slot": {k: s[k] for k in ("utt", "start", "end", "dur", "prev_b_utt", "prev_b_start", "prev_b_end", "next_b_start")},
                "onset_frac": onset, "third_party": {"name": third[0], "relation": third[1]},
                "topic_hints": {"side_talk": hints[0], "neutral": hints[1]},
                "assistant_words_before_event": words_before(
                    next(u["text"] for u in r["utterances"] if u["idx"] == s["utt"]), onset),
                "texts": texts, "model": model, "prompt_sha1": prompt_sha}

    t0 = time.time()
    with cf.ThreadPoolExecutor(args.workers) as ex, open(out, "a", encoding="utf-8") as f:
        for fut in cf.as_completed({ex.submit(work, j): j for j in todo}):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                print("FAIL", type(e).__name__, str(e)[:120])
                continue
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
                if n_ok % 25 == 0:
                    print(f"  {n_ok} done, {n_fail} failed, {time.time() - t0:.0f} s")
    print(f"done: {n_ok} written, {n_fail} failed, {time.time() - t0:.0f} s -> {out}")
    if n_ok:
        last = rec
        for k in KEYS:
            print(f"  {k:20s} {last['texts'][k]}")


if __name__ == "__main__":
    main()
