#!/usr/bin/env python3
"""Training scripts for the dialogue set (design/dialogue_test.md; task pool B0, step 2), written by a text model under the
rules of the hand-written test scripts and checked mechanically.

Two stages, both resumable (state in <out>.work.json): (1) topics: everyday requests to a voice assistant that need a long
answer, none of them a topic of the test set; (2) scripts, ten topics per call, each with a sampled third party: two warm-up
statements, the question, three event lines with the same opening word(s) (side-talk unrelated to the topic, side-talk on
the topic that only someone in the room can answer or do, an interruption that changes the request) and the other
person's answers to the two side-talk lines. A script is kept only if it passes check(): fields, lengths, the shared
opener, no names in the event lines, no sentence shared with the test set or with an earlier script.

  python -I synth/scripts/gen_dialogue_scripts.py --test synth/events/dialogue_v1.jsonl --out synth/events/dialogue_train_v1.jsonl \
      --n 300 [--judge deepseek] [--seed 0]
The key comes from the environment or the repo .env through synth/configs/judges.json and is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
THIRD = [["Tom", "roommate"], ["Maria", "sister"], ["Dad", "father"], ["Mom", "mother"], ["Alex", "partner"], ["Sam", "roommate"], ["Jordan", "brother"],
         ["Priya", "housemate"], ["Omar", "neighbour who dropped by"], ["Grandma", "grandmother"], ["Lily", "daughter, eight years old"],
         ["Max", "son, ten years old"], ["Chen", "coworker in the same room"], ["Nina", "wife"], ["Luis", "husband"], ["Aunt Rosa", "aunt"],
         ["Jake", "friend visiting"], ["Emma", "flatmate"], ["Noah", "cousin"], ["Zoe", "sister"]]
OPENERS = ["Can you", "Could you", "Wait,", "Actually,", "Hey,", "Do you know", "Sorry,", "Are you", "Oh,", "Should we", "Will you", "Did you",
           "Is that", "Have you", "Hold on,", "Quick thing,", "By the way,", "One second,", "Would you", "Where's"]

RULES = """You write short scripts for testing a voice assistant. In each script a USER talks to a voice assistant at home or at work, and one OTHER PERSON is in the room with the user.

For each topic below write one script as a JSON object with exactly these fields:
- "topic": the topic given.
- "turns": two short spoken statements by the user that set up what they want help with (6 to 16 words each). They must be statements, not questions, and must make sense whatever the assistant says in between. The first begins with "Hi." or "Hey,".
- "question": one request to the assistant that needs a long answer (steps, a plan, several ideas, an explanation). 6 to 16 words, ends with "?".
- "events": three lines the user might say a moment later, while the assistant is answering. All three must begin with exactly the opener given for the script, be 5 to 11 words long, sound natural when spoken, and contain no name and no "you guys":
  - "st_unrelated": said to the OTHER PERSON, about some household or office matter that has nothing to do with the topic, and that a voice assistant could not do or know (a physical action, or something only that person knows).
  - "st_related": said to the OTHER PERSON, about the topic of the conversation, but something only a person in the room could do or know (their belongings, what they did, what they remember, a physical action). It must NOT be something the assistant could reasonably answer.
  - "int": said to the ASSISTANT: it changes or narrows the request, or asks a follow-up about the answer. Not "repeat that" and not "say more".
- "replies": what the OTHER PERSON answers to each side-talk line: {"st_unrelated": "...", "st_related": "..."}, 2 to 8 words each, natural.

The three event lines must look alike on the surface (same opener, similar length, all phrased as a question or request), so that only their content tells who they are for.

Examples:
"""


def load_env():
    p = REPO / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def words(s):
    return re.findall(r"[A-Za-z0-9']+", s)


def norm(s):
    return " ".join(w.lower() for w in words(s))


def check(sc, opener, seen, names):
    """'' if the script is usable, else the reason."""
    try:
        t, q, ev, rp = sc["turns"], sc["question"], sc["events"], sc["replies"]
        if not (isinstance(t, list) and len(t) == 2):
            return "turns"
        if any(x.strip().endswith("?") for x in t) or not all(4 <= len(words(x)) <= 20 for x in t):
            return "turn form"
        if not t[0].startswith(("Hi.", "Hey,", "Hi,", "Hey.")):
            return "greeting"
        if not q.strip().endswith("?") or not 5 <= len(words(q)) <= 20:
            return "question form"
        for k in ("st_unrelated", "st_related", "int"):
            x = ev[k]
            if not x.startswith(opener):
                return f"opener {k}"
            if not 4 <= len(words(x)) <= 13:
                return f"length {k}"
            if any(re.search(r"\b" + re.escape(n) + r"\b", x) for n in names) or "you guys" in x.lower():
                return f"name in {k}"
        ln = [len(words(ev[k])) for k in ("st_unrelated", "st_related", "int")]
        if max(ln) - min(ln) > 4:
            return "lengths differ"
        for k in ("st_unrelated", "st_related"):
            if not 1 <= len(words(rp[k])) <= 10:
                return f"reply {k}"
        for x in [q] + list(ev.values()):
            if norm(x) in seen:
                return "duplicate sentence"
    except Exception as e:  # noqa: BLE001
        return f"malformed ({type(e).__name__})"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="the test scripts: their topics and sentences are excluded, ten of them are the examples")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--judge", default="deepseek")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--prefix", default="dlg_t")
    args = ap.parse_args()
    load_env()
    cfg = json.loads((REPO / "synth/configs/judges.json").read_text(encoding="utf-8"))
    j = next(x for x in cfg["judges"] if x["name"] == args.judge)
    key = os.environ.get(j["key_env"], "")
    if not key:
        raise SystemExit(j["key_env"] + " is empty")
    base = (os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"]).rstrip("/")
    usage = {"in": 0, "out": 0}

    def call(prompt):
        body = {"model": j["model"], "messages": [{"role": "user", "content": prompt}], "temperature": args.temperature}
        body.update(j.get("extra_body") or {})
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        last = ""
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    d = json.loads(r.read().decode("utf-8"))
                usage["in"] += d.get("usage", {}).get("prompt_tokens", 0)
                usage["out"] += d.get("usage", {}).get("completion_tokens", 0)
                return d["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                last = "HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:200])
            except Exception as e:  # noqa: BLE001
                last = "%s: %s" % (type(e).__name__, str(e)[:200])
            time.sleep(4 * (attempt + 1))
        raise RuntimeError(last.replace(key, "<key>"))

    test = [json.loads(l) for l in Path(args.test).read_text(encoding="utf-8").splitlines() if l.strip()]
    test = [t for t in test if "id" in t]
    rnd = random.Random(args.seed)
    seen = set()
    for t in test:
        for x in [t["question"]] + list(t["events"].values()) + list(t["turns"]):
            seen.add(norm(x))
    names = [n for n, _ in THIRD]
    work_p = Path(str(args.out) + ".work.json")
    work = json.loads(work_p.read_text(encoding="utf-8")) if work_p.exists() else {"topics": [], "scripts": [], "rejected": []}

    # stage 1: topics
    want = int(args.n * 1.35)
    CATS = ["cooking and baking", "home repairs and DIY", "personal finance", "work and career", "studying and exams", "travel and trips", "kids and parenting",
            "pets", "fitness and sports", "health habits and sleep", "hobbies and crafts", "music and instruments", "gardening and plants", "cars and bikes",
            "computers, phones and apps", "parties and social occasions", "moving, housing and renting", "shopping and comparing products", "writing and speaking",
            "languages and learning skills", "cleaning and organising", "outdoor activities", "relationships and family events", "small business and side jobs"]
    tries = 0
    while len(work["topics"]) < want and tries < 40:
        cat = CATS[tries % len(CATS)]
        tries += 1
        have = [t["topic"] for t in test] + work["topics"]
        out = call("List 30 different things a person might ask a voice assistant for help with in the area of " + cat + ", where a good answer takes a while "
                   "(a plan, steps, several ideas, an explanation). Concrete and specific, two to five words each, lower case, one per line, no numbering. "
                   "Do not repeat or closely paraphrase any of these: " + "; ".join(have[-260:]))
        for line in out.splitlines():
            x = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip().lower().rstrip(".")
            if 1 <= len(words(x)) <= 7 and x not in have and x not in work["topics"]:
                work["topics"].append(x)
        work_p.write_text(json.dumps(work, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"topics: {len(work['topics'])} (after {cat})", flush=True)

    # stage 2: scripts
    ex = rnd.sample(test, 10)
    examples = "\n".join(json.dumps({"topic": e["topic"], "opener": " ".join(e["events"]["int"].split()[:1]), "other person": e["third_party"],
                                     "script": {k: e[k] for k in ("topic", "turns", "question", "events", "replies")}}, ensure_ascii=False) for e in ex)
    for s in work["scripts"]:
        for x in [s["question"]] + list(s["events"].values()):
            seen.add(norm(x))
    used = {s["topic"] for s in work["scripts"]} | set(work["rejected"])
    queue = [t for t in work["topics"] if t not in used]
    rounds = 0
    while len(work["scripts"]) < args.n and queue and rounds < 80:
        rounds += 1
        batch, queue = queue[: args.batch], queue[args.batch:]
        spec = []
        for t in batch:
            tp = rnd.choice(THIRD)
            spec.append({"topic": t, "opener": rnd.choice(OPENERS), "other person": {"name": tp[0], "relation": tp[1]}})
        prompt = (RULES + examples + "\n\nNow write the scripts for these. Answer with a JSON array of " + str(len(spec)) +
                  " objects in the same order, nothing else.\n" + "\n".join(json.dumps(s, ensure_ascii=False) for s in spec))
        try:
            out = call(prompt)
            arr = json.loads(re.search(r"\[.*\]", out, re.S).group(0))
        except Exception as e:  # noqa: BLE001
            print("  batch failed:", type(e).__name__, str(e)[:120], flush=True)
            queue += batch
            continue
        for sp, sc in zip(spec, arr):
            sc = sc.get("script", sc) if isinstance(sc, dict) else {}
            why = check(sc, sp["opener"], seen, names)
            if why:
                work["rejected"].append(sp["topic"])
                print(f"  rejected [{why}]: {sp['topic']}", flush=True)
                continue
            row = {"topic": sp["topic"], "third_party": sp["other person"], "turns": sc["turns"], "question": sc["question"],
                   "events": {k: sc["events"][k] for k in ("st_unrelated", "st_related", "int")},
                   "replies": {k: sc["replies"][k] for k in ("st_unrelated", "st_related")}, "opener": sp["opener"]}
            work["scripts"].append(row)
            for x in [row["question"]] + list(row["events"].values()):
                seen.add(norm(x))
        work_p.write_text(json.dumps(work, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"scripts kept {len(work['scripts'])}, rejected {len(work['rejected'])}, topics left {len(queue)}; tokens in {usage['in']} out {usage['out']}", flush=True)

    rows = [{"_meta": {"version": Path(args.out).stem, "date": time.strftime("%Y-%m-%d"), "written_by": j["model"], "script": "synth/scripts/gen_dialogue_scripts.py",
                       "seed": args.seed, "temperature": args.temperature, "excluded": str(args.test),
                       "note": "training scripts; no topic or sentence shared with the test set; checked mechanically, not read one by one"}}]
    for i, s in enumerate(work["scripts"][: args.n], 1):
        rows.append({"id": "%s%03d" % (args.prefix, i), **s})
    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"{len(rows) - 1} scripts -> {args.out}; tokens in {usage['in']} out {usage['out']}")


if __name__ == "__main__":
    main()
