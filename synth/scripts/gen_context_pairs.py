#!/usr/bin/env python3
"""Training pairs for the context-only addressee test (design/dialogue_test.md section 25), written by a text model under
mechanical checks. Output rows have the format of synth/events/ambiguity_v0_scripts.jsonl, so the same TTS, layout and
scheduler code plays them.

A pair has one event sentence and two contexts that differ only in the user's second line:
  recent     context A: "<assistant>, <question>"        context B: "<other person>, <question>" and the other person answers
  announced  the other person reads a note in both contexts; the second line says who the question after the note is for

What is kept apart from the test pairs (--test, the 40 pairs of ambiguity_v0_scripts.jsonl): topics, every sentence
(compared after lower-casing and stripping punctuation), and the other person's names. The assistant's and the user's names
are the test set's (Aster, Riley): the system's own name is fixed. The announced pairs use other wordings of the second line
than the test set's.

  python -I synth/scripts/gen_context_pairs.py --test synth/events/ambiguity_v0_scripts.jsonl \
      --out synth/events/ambiguity_train_v1_scripts.jsonl --n 300

The key comes from the environment or the repo .env through synth/configs/judges.json and is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASSISTANT, USER = "Aster", "Riley"
NAMES = ["Maya", "Omar", "Leo", "Hana", "Ben", "Zoe", "Ivan", "Tara", "Noah", "Mia", "Raj", "Elena", "Kofi", "Lucy", "Owen", "Sara",
         "Diego", "Anna", "Felix", "Ruth", "Tom", "Lena", "Marco", "Aisha"]
NAMES_ALT = ["Wren", "Jonas", "Amara", "Theo", "Nadia", "Kenji", "Rosa", "Milo", "Ingrid", "Samir", "Chloe", "Dmitri", "Yara", "Oscar", "Leila", "Hugo",
             "Freya", "Mateo", "Noor", "Elias", "Greta", "Tariq", "Imani", "Bruno"]   # --names alt: none of these is in NAMES or the test set
RELATIONS = ["roommate", "partner", "housemate", "classmate", "flatmate", "friend", "colleague", "cousin", "neighbor"]
EVENT_REPEATS = 2   # an event sentence may serve at most this many training pairs; none is a test sentence
EXAMPLE_EVENTS = ["Is that enough time for everything?", "What should we sort out first?", "Is that going too far?"]
KINDS = ["clarification", "verification", "choice", "timing", "constraints", "planning", "feedback", "coordination"]
TURN1 = ["{A}, help me {task}. {N} is here with me.",
         "{A}, I need you to help me {task}. My {rel} {N} is here too.",
         "{A}, can you help me {task}? {N} is sitting next to me.",
         "{A}, I want to {task}. {N} is with me."]
# (context A, context B); none of these is the test set's wording
ANNOUNCED = [("{N}, could you read the note out loud? {A}, the question after it is for you.",
              "{N}, could you read the note out loud? The question after it is for you; {A}, carry on with what we were doing."),
             ("{N}, read us the note, please. {A}, I will ask you something right after.",
              "{N}, read us the note, please. I will ask you something right after; {A}, just keep going with the task."),
             ("{N}, go ahead and read the note. Then I have a question for {A}.",
              "{N}, go ahead and read the note. Then I have a question for you, not for {A}.")]

RULES = """You are writing short scripts for a study of a voice assistant. A user is working on something with a voice assistant while another person is in the room. For each item below write one JSON object. All text is spoken English, natural and plain. Never write the name of any person or assistant, and never write "you guys", "you two" or "both of you".

Fields:
- "topic": the topic given.
- "task": what the user wants help with, as a phrase that completes "help me ___": it starts with a verb in its base form and has 4 to 12 words.
- "question": if "cue" is "recent": a question about the task that the user could put equally well to the assistant or to the other person (either could know or have a view); 5 to 12 words; ends with "?". If "cue" is "announced": the empty string.
- "line": if "cue" is "recent": the other person's answer to that question, one concrete sentence of 8 to 18 words. If "cue" is "announced": one sentence that the other person reads aloud from a note about the task, beginning "The note says", "The notes say", "The draft says" or "The list says"; 10 to 22 words.
- "event": a short follow-up the user says next, of the kind given in "kind". It must make equally good sense said to the assistant or to the other person, as a reaction to "line". 4 to 8 words, ends with "?", and its words must not show who it is for. The sentences in the list "already used" are forbidden: write a different one, and make the events in your answer differ from each other.

Kinds: clarification = asks to repeat, explain, or give an example; verification = asks whether something is right or complete; choice = asks for a preference or a recommendation; timing = asks about when or how long; constraints = asks to shorten, simplify, slow down, or leave something out; planning = asks what to do, bring, or handle next; feedback = asks for an opinion or judgement; coordination = asks for help, a check, or whether to go ahead.

Examples:
{"topic": "a camping trip", "cue": "recent", "kind": "timing", "script": {"topic": "a camping trip", "task": "plan the gear for our camping trip next month", "question": "how many nights are you thinking of staying?", "line": "I was thinking two nights, leaving Friday after lunch and coming back Sunday.", "event": "Is that enough time for everything?"}}
{"topic": "a bake sale", "cue": "announced", "kind": "planning", "script": {"topic": "a bake sale", "task": "organise the tables for our school bake sale", "question": "", "line": "The note says we have four tables, two volunteers per shift, and no price list yet.", "event": "What should we sort out first?"}}
{"topic": "a job application letter", "cue": "recent", "kind": "feedback", "script": {"topic": "a job application letter", "task": "tighten the opening paragraph of my application letter", "question": "what would you cut from the first paragraph?", "line": "I would drop the sentence about your hobbies and start with the internship.", "event": "Is that going too far?"}}
"""

CATS = ["trips and travel", "studying and coursework", "events and parties", "household chores and organising", "shared money and budgets", "writing and presentations",
        "clubs, teams and volunteering", "cooking and meals", "moving and housing", "hobbies, games and crafts", "work projects and meetings", "shopping and comparing options"]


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


BANNED = [ASSISTANT, USER, "you guys", "you two", "both of you"]


def has_name(x, names):
    return any(re.search(r"\b" + re.escape(n) + r"\b", x, re.I) for n in names)


def check(sc, cue, seen, names, forbidden, ev_count):
    """'' if the pair is usable, else the reason."""
    try:
        task, q, line, ev = sc["task"].strip(), (sc.get("question") or "").strip(), sc["line"].strip(), sc["event"].strip()
        for k, x in (("task", task), ("question", q), ("line", line), ("event", ev)):
            if has_name(x, names) or any(b.lower() in x.lower() for b in BANNED):
                return f"name in {k}"
        if not 3 <= len(words(task)) <= 14 or task[-1] in ".?!" or not task[0].islower():
            return "task form"
        if cue == "recent":
            if not q.endswith("?") or not 4 <= len(words(q)) <= 14:
                return "question form"
            if not 6 <= len(words(line)) <= 22:
                return "line length"
        else:
            if q:
                return "question not empty"
            if not line.startswith(("The note says", "The notes say", "The draft says", "The list says")) or not 8 <= len(words(line)) <= 26:
                return "note form"
        if not ev.endswith("?") or not 4 <= len(words(ev)) <= 8:
            return "event form"
        if norm(ev) in forbidden:
            return "event is a test or example sentence"
        if ev_count[norm(ev)] >= EVENT_REPEATS:
            return "event used %d times" % EVENT_REPEATS
        for k, x in (("line", line),) + ((("question", q),) if q else ()):
            if norm(x) in seen:
                return f"duplicate {k}"
    except Exception as e:  # noqa: BLE001
        return f"malformed ({type(e).__name__})"
    return ""


def low1(s):
    return s if s.startswith(("I ", "I'")) else s[0].lower() + s[1:]


def assemble(pid, sp, sc, rnd):
    n, rel = sp["other person"]["name"], sp["other person"]["relation"]
    f = {"A": ASSISTANT, "N": n, "rel": rel, "task": sc["task"].strip()}
    turn1 = rnd.choice(TURN1).format(**f)
    if sp["cue"] == "recent":
        q = low1(sc["question"].strip())
        a, b = f"{ASSISTANT}, {q}", f"{n}, {q}"
    else:
        ta, tb = rnd.choice(ANNOUNCED)
        a, b = ta.format(**f), tb.format(**f)
    announced = sp["cue"] == "announced"
    return {"id": pid, "topic": sp["topic"], "third_party": {"name": n, "relation": rel}, "category": sp["kind"],
            "context_cue": "announced_next_addressee" if announced else "recent_addressee", "names": {"assistant": ASSISTANT, "user": USER},
            "lines": {"turn1": turn1, "turn2_a": a, "turn2_b": b, "ev_amb": sc["event"].strip()}, "replies": {"amb": sc["line"].strip()},
            "arms": {"ctx_me": {"turn2": "turn2_a", "reply": announced}, "ctx_other": {"turn2": "turn2_b", "reply": True}},
            "review_status": "llm_written_mechanical_checks_only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="the test pairs (ambiguity_v0_scripts.jsonl): topics, sentences and names excluded")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--announced", type=float, default=0.25, help="share of announced pairs")
    ap.add_argument("--judge", default="deepseek")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--prefix", default="ctx_t")
    ap.add_argument("--exclude", action="append", default=[], help="more pair files (e.g. ambiguity_train_v1_scripts.jsonl) whose topics, sentences and other-person names are excluded too")
    ap.add_argument("--names", default="main", choices=["main", "alt"], help="other-person name list: main (the first training set's) or alt (24 other names, for --exclude runs)")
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
    for ex in args.exclude:     # earlier training pairs: kept apart like the test pairs (design section 26.2)
        more = [json.loads(l) for l in Path(ex).read_text(encoding="utf-8").splitlines() if l.strip()]
        test += [t for t in more if "id" in t]
    names_pool = NAMES if args.names == "main" else NAMES_ALT
    test_names = sorted({t["third_party"]["name"] for t in test})
    assert not set(test_names) & set(names_pool), "a training name is an excluded name: %s" % sorted(set(test_names) & set(names_pool))
    all_names = names_pool + test_names
    seen = set()
    for t in test:
        for x in list(t["lines"].values()) + list(t["replies"].values()):
            seen.add(norm(x))
    test_events = [t["lines"]["ev_amb"] for t in test]
    forbidden = {norm(x) for x in test_events + EXAMPLE_EVENTS} | set(seen)
    ev_count = Counter()
    rnd = random.Random(args.seed)
    work_p = Path(str(args.out) + ".work.json")
    work = json.loads(work_p.read_text(encoding="utf-8")) if work_p.exists() else {"topics": [], "pairs": [], "rejected": []}

    # stage 1: topics
    want = int(args.n * 1.5)
    tries = 0
    test_topics = [t["topic"] for t in test]
    while len(work["topics"]) < want and tries < 40:
        cat = CATS[tries % len(CATS)]
        tries += 1
        have = test_topics + work["topics"]
        out = call("List 30 different everyday things that two people might work on together with a voice assistant's help (planning, choosing, writing, "
                   "organising, checking, scheduling), in the area of " + cat + ". Noun phrases of two to five words, lower case, beginning with 'a', 'an', "
                   "'the' or a verb in -ing form, one per line, no numbering. Do not repeat or closely paraphrase any of these: " + "; ".join(have[-300:]))
        for line in out.splitlines():
            x = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip().lower().rstrip(".")
            if 2 <= len(words(x)) <= 7 and x not in have and x not in work["topics"]:
                work["topics"].append(x)
        work_p.write_text(json.dumps(work, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"topics: {len(work['topics'])} (after {cat})", flush=True)

    # stage 2: pairs
    def note(p):
        ev_count[norm(p["lines"]["ev_amb"])] += 1
        for k in ("turn2_a", "turn2_b"):
            seen.add(norm(p["lines"][k]))
        seen.add(norm(p["replies"]["amb"]))
        if p["context_cue"] == "recent_addressee":
            seen.add(norm(p["lines"]["turn2_a"].split(", ", 1)[-1]))   # the question without the name

    for p in work["pairs"]:
        note(p)
    used = {p["topic"] for p in work["pairs"]} | set(work["rejected"])
    queue = [t for t in work["topics"] if t not in used]
    rounds = 0
    while len(work["pairs"]) < args.n and queue and rounds < 120:
        rounds += 1
        batch, queue = queue[: args.batch], queue[args.batch:]
        spec = []
        for t in batch:
            i = len(work["pairs"]) + len(spec) + rounds
            spec.append({"topic": t, "cue": "announced" if rnd.random() < args.announced else "recent", "kind": KINDS[i % len(KINDS)],
                         "other person": {"name": rnd.choice(names_pool), "relation": rnd.choice(RELATIONS)}})
        used_ev = test_events + EXAMPLE_EVENTS + sorted({p["lines"]["ev_amb"] for p in work["pairs"]})
        prompt = (RULES + "\nalready used: " + json.dumps(used_ev, ensure_ascii=False) + "\n\nNow write the scripts for these. Answer with a JSON array of " +
                  str(len(spec)) + " objects in the same order, nothing else.\n" +
                  "\n".join(json.dumps({k: s[k] for k in ("topic", "cue", "kind")}, ensure_ascii=False) for s in spec))
        try:
            out = call(prompt)
            arr = json.loads(re.search(r"\[.*\]", out, re.S).group(0))
        except Exception as e:  # noqa: BLE001
            print("  batch failed:", type(e).__name__, str(e)[:120], flush=True)
            queue += batch
            continue
        for sp, sc in zip(spec, arr):
            sc = sc.get("script", sc) if isinstance(sc, dict) else {}
            why = check(sc, sp["cue"], seen, all_names, forbidden, ev_count)
            if why:
                work["rejected"].append(sp["topic"])
                print(f"  rejected [{why}]: {sp['topic']}", flush=True)
                continue
            row = assemble("", sp, sc, rnd)
            work["pairs"].append(row)
            note(row)
        work_p.write_text(json.dumps(work, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"pairs kept {len(work['pairs'])}, rejected {len(work['rejected'])}, topics left {len(queue)}; tokens in {usage['in']} out {usage['out']}", flush=True)

    pairs = work["pairs"][: args.n]
    for i, p in enumerate(pairs, 1):
        p["id"] = "%s%03d" % (args.prefix, i)
    n_lines = sum(len(p["lines"]) + len(p["replies"]) for p in pairs)
    cues = Counter(p["context_cue"] for p in pairs)
    head = {"_meta": {"version": Path(args.out).stem, "date": time.strftime("%Y-%m-%d"), "written_by": j["model"], "script": "synth/scripts/gen_context_pairs.py",
                      "design": "design/dialogue_test.md section 25", "seed": args.seed, "temperature": args.temperature, "excluded": [str(args.test)] + list(args.exclude), "names": args.names,
                      "n_pairs": len(pairs), "n_tts_lines": n_lines, "cues": dict(cues),
                      "arms": {"ctx_me": "context A: the second line says the next question is for the assistant", "ctx_other": "context B: it is for the other person"},
                      "note": "training pairs; no topic, sentence or other-person name shared with the test pairs; checked mechanically, not read one by one"}}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs -> {args.out}; cues {dict(cues)}; {n_lines} lines to render; tokens in {usage['in']} out {usage['out']}")


if __name__ == "__main__":
    main()
