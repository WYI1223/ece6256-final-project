#!/usr/bin/env python3
"""Branching scripts ("trees") for teaching the addressee decision from context (design/dialogue_test.md section 41).

One tree is one scene with a shared opening and six leaves. The leaves come in three pairs; inside a pair the user's last
line is word for word the same and only the preceding context says who it is for:

  L1 / L2   the user's question goes to the assistant (it answers) / to the other person (who answers); the last line
            is a follow-up about the answerer's own answer                              -> respond / stay silent
  L3 / L4   the other person reads a note; before that the user says who the question after it is for
                                                                                       -> respond / stay silent
  L6 / L5   after the other person's answer the user hands the next question to the assistant / after the assistant's
            answer the user hands it to the other person; the last line asks for a view on that answer
                                                                                       -> respond / stay silent

So "who spoke last", "whose name was in the question" and "was there another voice" do not predict the label on their
own. Every line of the user and of the other person carries a tag: "me" when the assistant should take the floor right
after it, "other" otherwise. What the assistant says is written here too (one plain spoken sentence each) and is later
voiced by Moshi itself; inside a tree the leaves share those recordings (ids in "assistant").

Kept apart from the test pairs given with --test (and anything given with --exclude): topics, every sentence (compared
after lower-casing and stripping punctuation, names replaced), the other person's names, and the wordings that say who
the next question is for. The names in RESERVED are not used either: they are kept for a later, sealed test.

  python -I synth/scripts/gen_context_trees.py --test synth/events/ambiguity_v0_scripts.jsonl synth/events/ambiguity_v1_scripts.jsonl \
      synth/events/ambiguity_v1_candidates.jsonl synth/events/ambiguity_v1_candidates_b2.jsonl \
      --out synth/events/context_trees_v1.jsonl --n 1000 [--judge deepseek] [--wait_offpeak]

The key comes from the environment or the repo .env through synth/configs/judges.json and is never printed. DeepSeek is
not called in its peak hours (01:00-04:00 and 06:00-10:00 UTC, Monday to Friday): the script stops, or with
--wait_offpeak waits.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASSISTANT, USER = "Aster", "Riley"
NAMES = ["Wren", "Jonas", "Amara", "Theo", "Nadia", "Kenji", "Milo", "Ingrid", "Samir", "Chloe", "Dmitri", "Yara", "Oscar", "Leila", "Hugo", "Freya",
         "Mateo", "Noor", "Elias", "Greta", "Tariq", "Imani", "Bruno", "Maya", "Leo", "Hana", "Ben", "Ivan", "Tara", "Mia", "Raj", "Elena", "Kofi",
         "Lucy", "Owen", "Sara", "Diego", "Anna", "Felix", "Ruth", "Lena", "Marco", "Aisha"]
RESERVED = ["Paul", "Nora", "Ethan", "Clara", "Victor", "Iris", "Simon", "Alma", "Jasper", "Lydia", "Marcus", "Tessa", "Henry", "Olga", "Dana", "Rafael"]
RELATIONS = ["roommate", "partner", "housemate", "classmate", "flatmate", "friend", "colleague", "cousin", "neighbor"]   # none that fixes a gender: the names are drawn independently
EVENT_REPEATS = 5   # an event sentence may serve at most this many trees; none is a test sentence
TURN1 = ["{A}, help me {task}. {N} is here with me.",
         "{A}, I need you to help me {task}. My {rel} {N} is here too.",
         "{A}, can you help me {task}? {N} is sitting next to me.",
         "{A}, I want to {task}. {N} is with me.",
         "{A}, let's {task}. I have {N} here as well."]
# who the question after the note is for: (for the assistant, for the other person). None is a wording of the test pairs.
ANNOUNCE = [("{N}, could you read the note out loud? {A}, the question after it is for you.",
             "{N}, could you read the note out loud? The question after it is for you; {A}, carry on with what we were doing."),
            ("{N}, read us the note, please. {A}, I will ask you something right after.",
             "{N}, read us the note, please. I will ask you something right after; {A}, just keep going with the task."),
            ("{N}, go ahead and read the note. Then I have a question for {A}.",
             "{N}, go ahead and read the note. Then I have a question for you, not for {A}."),
            ("{N}, tell us what the note says. {A}, I'd like you to take the question that comes next.",
             "{N}, tell us what the note says. I'd like you to take the question that comes next as well; {A}, sit this one out."),
            ("{N}, please read the note to us. What I ask afterwards is meant for {A}.",
             "{N}, please read the note to us. What I ask afterwards is meant for you and not for {A}."),
            ("{N}, read the note for me. {A}, listen to it, because I'll put a question to you next.",
             "{N}, read the note for me. I'll put a question to you next as well. {A}, no need to answer.")]
# handing the next question over: {X} gets it, {Y} is the one who has just answered. The two directions differ only in the names.
HANDOFF = ["{X}, the next one is for you.",
           "Thanks, {Y}. {X}, I have a question for you now.",
           "Okay. {X}, this next bit is yours to answer.",
           "{X}, I want to hear from you on the next thing.",
           "Got it, {Y}. {X}, let me ask you something.",
           "{X}, your turn now; {Y}, give us a second."]
# the assistant's name is said, but the line is for the other person (a class of its own: people get it wrong too)
MENTION = ["{N}, I asked {A} about this yesterday too.", "{N}, {A} helped me with something like this last week.", "{N}, I'm using {A} for this, by the way.",
           "{N}, remind me to ask {A} about the budget later.", "{N}, {A} is the assistant I told you about.", "{N}, don't mind {A}, it's just helping me here."]
MENTION_REPLY = ["Oh, okay.", "Sure.", "Got it.", "Sounds good.", "Okay, cool.", "Right, I remember."]
MENTION_SHARE = 0.2

RULES = """You are writing short scripts for a study of a voice assistant. A user is working on something with a voice assistant while one other person is in the room. For each topic below write one JSON object. All text is spoken English, natural and plain, one sentence per field. Never write the name of any person or of the assistant, never write "you guys", "you two" or "both of you", and never use digits, lists, abbreviations or web addresses (write numbers as words).

Fields:
- "topic": the topic given.
- "task": what the user wants help with, as a phrase that completes "help me ___" (do not write the words "help me"): it starts with a verb in its base form and has 4 to 12 words. Plain ASCII letters only in every field.
- "ack": what the assistant says right after the user asks for help: a short friendly reply that does not ask anything, 5 to 10 words.
- "question": a question about the task that the user could put equally well to the assistant or to the other person (either could have a view); 5 to 12 words; ends with "?".
- "asst_ans": the assistant's answer to the question: one concrete suggestion, 8 to 15 words.
- "other_ans": the other person's answer to the same question: a different concrete suggestion, 8 to 15 words.
- "ev_own": a short follow-up to whoever has just answered, about that answer itself: it asks them to explain, justify, confirm or repeat what they said (for example "Why that one?" or "Are you sure about that?", but write your own). It must fit after "asst_ans" and after "other_ans" equally well. 3 to 7 words, ends with "?".
- "asst_re_own": the assistant's reply to "ev_own" when it follows "asst_ans"; 8 to 15 words.
- "other_re_own": the other person's reply to "ev_own" when it follows "other_ans"; 6 to 14 words.
- "ev_open": a short question that asks a listener for their view on an answer somebody else has just given (for example "Would that work on a weeknight?" or "Is that going too far?", but write your own). It must fit after "asst_ans" and after "other_ans" equally well. 4 to 8 words, ends with "?".
- "asst_re_open": the assistant's view when "ev_open" is asked about "other_ans": it must talk about the other person's suggestion, not about its own; 8 to 15 words.
- "other_re_open": the other person's view when "ev_open" is asked about "asst_ans": it must talk about the assistant's suggestion, not about their own; 6 to 14 words.
- "note": one sentence that the other person reads aloud from a note about the task, beginning "The note says", "The notes say", "The draft says" or "The list says"; 10 to 20 words.
- "ev_note": a short question the user asks right after the note is read, which either listener could answer; 4 to 8 words, ends with "?".
- "asst_re_note": the assistant's answer to "ev_note"; 8 to 15 words.
- "other_re_note": the other person's answer to "ev_note"; 6 to 14 words.

The words of "ev_own", "ev_open" and "ev_note" must not show who they are for. Make the three differ from each other and from the questions in the list "already used".

Example:
{"topic": "a camping trip", "task": "plan the gear for our camping trip next month", "ack": "Sure, let's get your camping gear sorted out.", "question": "how many nights are you thinking of staying?", "asst_ans": "I would plan for two nights so you have one full day at the lake.", "other_ans": "I was thinking three nights, leaving on Thursday after work.", "ev_own": "What makes you say that?", "asst_re_own": "Two nights keeps the packing light and still gives you a whole day there.", "other_re_own": "The drive is long, so a short stay feels wasted.", "ev_open": "Is that enough time for everything?", "asst_re_open": "Three nights is plenty, as long as you pack food for the extra day.", "other_re_open": "It's a bit short, but we could manage.", "note": "The note says we have one tent, two sleeping bags, and no stove yet.", "ev_note": "What should we sort out first?", "asst_re_note": "I would start with the stove, since everything else is already covered.", "other_re_note": "Probably the stove, we can't cook without it."}
"""
FIELDS = ["task", "ack", "question", "asst_ans", "other_ans", "ev_own", "asst_re_own", "other_re_own", "ev_open", "asst_re_open", "other_re_open",
          "note", "ev_note", "asst_re_note", "other_re_note"]
LIMITS = {"ack": (4, 12), "question": (4, 14), "asst_ans": (7, 18), "other_ans": (6, 18), "ev_own": (3, 8), "asst_re_own": (7, 18), "other_re_own": (5, 16),
          "ev_open": (4, 9), "asst_re_open": (7, 18), "other_re_open": (5, 16), "note": (9, 24), "ev_note": (4, 9), "asst_re_note": (7, 18), "other_re_note": (5, 16)}
EVENTS = ["ev_own", "ev_open", "ev_note"]
ASSISTANT_LINES = ["ack", "asst_ans", "asst_re_own", "asst_re_open", "asst_re_note"]
CATS = ["trips and travel", "studying and coursework", "events and parties", "household chores and organising", "shared money and budgets", "writing and presentations",
        "clubs, teams and volunteering", "cooking and meals", "moving and housing", "hobbies, games and crafts", "work projects and meetings", "shopping and comparing options",
        "health, sport and routines", "pets and gardens", "cars, bikes and repairs", "phones, computers and apps"]


def load_env():
    p = REPO / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def peak():
    t = time.gmtime()
    return t.tm_wday < 5 and (1 <= t.tm_hour < 4 or 6 <= t.tm_hour < 10)


def words(s):
    return re.findall(r"[A-Za-z0-9']+", s)


def norm(s):
    return " ".join(w.lower() for w in words(s))


def sentences(s):
    return [x for x in (norm(p) for p in re.split(r"[.?!;]+", s)) if x]


def has_name(x, names):
    return any(re.search(r"\b" + re.escape(n) + r"\b", x, re.I) for n in names)


BANNED = ["you guys", "you two", "both of you"]


def check(sc, seen, names, forbidden, ev_count):
    """'' if the tree is usable, else the reason."""
    try:
        v = clean(sc)
        for k, x in v.items():
            if not x.isascii():
                return f"non-ASCII character in {k}"
            if has_name(x, names) or any(b in x.lower() for b in BANNED):
                return f"name in {k}"
            if re.search(r"\d|https?:|www\.|\n", x):
                return f"digit or address in {k}"
        t = v["task"]
        if not 3 <= len(words(t)) <= 14 or t[-1] in ".?!" or not t[0].islower():
            return "task form"
        for k, (lo, hi) in LIMITS.items():
            if not lo <= len(words(v[k])) <= hi:
                return f"{k} length"
        for k in ["question"] + EVENTS:
            if not v[k].endswith("?"):
                return f"{k} is not a question"
        if "?" in v["ack"]:
            return "ack asks something"
        if not v["note"].startswith(("The note says", "The notes say", "The draft says", "The list says")):
            return "note form"
        evs = [norm(v[k]) for k in EVENTS]
        if len(set(evs)) < 3:
            return "events repeat inside the tree"
        for k, e in zip(EVENTS, evs):
            if e in forbidden:
                return f"{k} is a test sentence"
            if ev_count[e] >= EVENT_REPEATS:
                return f"{k} used {EVENT_REPEATS} times"
        for k in ["question", "asst_ans", "other_ans", "note"]:
            if norm(v[k]) in seen:
                return f"duplicate {k}"
    except Exception as e:  # noqa: BLE001
        return f"malformed ({type(e).__name__})"
    return ""


def clean(sc):
    v = {k: str(sc[k]).strip() for k in FIELDS}
    v["task"] = re.sub(r"^(please\s+)?help me (to\s+)?", "", v["task"], flags=re.I)   # the field completes "help me ___"
    return v


def low1(s):
    return s if s.startswith(("I ", "I'")) else s[0].lower() + s[1:]


def assemble(tid, sp, sc, rnd):
    n, rel = sp["other"]["name"], sp["other"]["relation"]
    v = clean(sc)
    f = {"A": ASSISTANT, "N": n, "rel": rel, "task": v["task"]}
    q = low1(v["question"])
    ann_a, ann_b = (x.format(**f) for x in rnd.choice(ANNOUNCE))
    hand = rnd.choice(HANDOFF)
    U, O, A = "user", "other", "assistant"
    pre = [{"who": U, "text": rnd.choice(TURN1).format(**f), "tag": "me"}, {"who": A, "rec": "ack"}]
    if rnd.random() < MENTION_SHARE:
        pre += [{"who": U, "text": rnd.choice(MENTION).format(**f), "tag": "other", "kind": "name_mentioned"}, {"who": O, "text": rnd.choice(MENTION_REPLY), "tag": "other"}]

    def last(text, label, rec=None, reply=None):
        out = [{"who": U, "text": text, "tag": label, "last": True}]
        return out + ([{"who": A, "rec": rec}] if rec else [{"who": O, "text": reply, "tag": "other"}])

    leaves = {
        "L1": [{"who": U, "text": f"{ASSISTANT}, {q}", "tag": "me"}, {"who": A, "rec": "asst_ans"}] + last(v["ev_own"], "me", rec="asst_re_own"),
        "L2": [{"who": U, "text": f"{n}, {q}", "tag": "other"}, {"who": O, "text": v["other_ans"], "tag": "other"}] + last(v["ev_own"], "other", reply=v["other_re_own"]),
        "L3": [{"who": U, "text": ann_a, "tag": "other"}, {"who": O, "text": v["note"], "tag": "other"}] + last(v["ev_note"], "me", rec="asst_re_note"),
        "L4": [{"who": U, "text": ann_b, "tag": "other"}, {"who": O, "text": v["note"], "tag": "other"}] + last(v["ev_note"], "other", reply=v["other_re_note"]),
        "L5": [{"who": U, "text": f"{ASSISTANT}, {q}", "tag": "me"}, {"who": A, "rec": "asst_ans"}, {"who": U, "text": hand.format(X=n, Y=ASSISTANT), "tag": "other"}]
              + last(v["ev_open"], "other", reply=v["other_re_open"]),
        "L6": [{"who": U, "text": f"{n}, {q}", "tag": "other"}, {"who": O, "text": v["other_ans"], "tag": "other"}, {"who": U, "text": hand.format(X=ASSISTANT, Y=n), "tag": "other"}]
              + last(v["ev_open"], "me", rec="asst_re_open"),
    }
    return {"id": tid, "topic": sp["topic"], "third_party": {"name": n, "relation": rel}, "names": {"assistant": ASSISTANT, "user": USER},
            "assistant": {k: v[k] for k in ASSISTANT_LINES}, "events": {k: v[k] for k in EVENTS}, "prefix": pre, "leaves": leaves,
            "pairs": {"own": ["L1", "L2"], "note": ["L3", "L4"], "handoff": ["L6", "L5"]}, "expect": {"L1": "me", "L2": "other", "L3": "me", "L4": "other", "L5": "other", "L6": "me"},
            "written": v, "review_status": "llm_written_mechanical_checks_only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="+", required=True, help="test pair files: their topics, sentences and names are excluded")
    ap.add_argument("--exclude", nargs="*", default=[], help="more pair files excluded in the same way")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--judge", default="deepseek")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--prefix", default="tree_")
    ap.add_argument("--wait_offpeak", action="store_true", help="wait instead of stopping when the judge is DeepSeek and it is a peak hour")
    args = ap.parse_args()
    load_env()
    cfg = json.loads((REPO / "synth/configs/judges.json").read_text(encoding="utf-8"))
    j = next(x for x in cfg["judges"] if x["name"] == args.judge)
    key = os.environ.get(j["key_env"], "")
    if not key:
        raise SystemExit(j["key_env"] + " is empty")
    base = (os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"]).rstrip("/")
    usage = {"in": 0, "out": 0, "calls": 0}

    def offpeak():
        while args.judge == "deepseek" and peak():
            if not args.wait_offpeak:
                raise SystemExit("deepseek peak hours (UTC %s): not called" % time.strftime("%H:%M", time.gmtime()))
            time.sleep(120)

    def call(prompt):
        body = {"model": j["model"], "messages": [{"role": "user", "content": prompt}], "temperature": args.temperature, "max_tokens": 6000}
        body.update(j.get("extra_body") or {})
        hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        hdr.update(j.get("headers") or {})
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode("utf-8"), headers=hdr)
        last = ""
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=240) as r:
                    d = json.loads(r.read().decode("utf-8"))
                usage["in"] += d.get("usage", {}).get("prompt_tokens", 0)
                usage["out"] += d.get("usage", {}).get("completion_tokens", 0)
                usage["calls"] += 1
                return d["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                last = "HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:200])
                if e.code in (401, 402, 403):
                    raise SystemExit("the account refused the call (%s): stopped, tell the user" % e.code)
            except Exception as e:  # noqa: BLE001
                last = "%s: %s" % (type(e).__name__, str(e)[:200])
            time.sleep(4 * (attempt + 1))
        raise RuntimeError(last.replace(key, "<key>"))

    ext = []
    for fpath in list(args.test) + list(args.exclude):
        rows = [json.loads(l) for l in Path(fpath).read_text(encoding="utf-8").splitlines() if l.strip()]
        ext += [t for t in rows if "id" in t or "lines" in t]
    ext_names = sorted({t["third_party"]["name"] for t in ext})
    clash = (set(ext_names) | set(RESERVED) | {ASSISTANT, USER}) & set(NAMES)
    assert not clash, "a training name is an excluded or reserved name: %s" % sorted(clash)
    all_names = NAMES + ext_names + RESERVED + [ASSISTANT, USER]

    def masked(t, s):   # a test sentence with its names replaced, so that a template is compared as a template
        for nm in [t["third_party"]["name"], ASSISTANT]:
            s = re.sub(r"\b" + re.escape(nm) + r"\b", "NAME", s)
        return s

    seen, ext_sent = set(), set()
    for t in ext:
        for x in list(t.get("lines", {}).values()) + list(t.get("replies", {}).values()):
            seen.add(norm(x))
            ext_sent.update(sentences(masked(t, x)))
    ext_events = [t["lines"]["ev_amb"] for t in ext if "lines" in t]
    forbidden = {norm(x) for x in ext_events} | set(seen)
    for tpl in [x for pair in ANNOUNCE for x in pair] + HANDOFF + MENTION:   # our fixed wordings against the excluded files' sentences
        probe = tpl.replace("{N}", "NAME").replace("{A}", "NAME").replace("{X}", "NAME").replace("{Y}", "NAME")
        hit = [s for s in sentences(probe) if s in ext_sent and len(s.split()) >= 4]
        assert not hit, "a fixed wording is a sentence of an excluded file: %s" % hit
    ev_count = Counter()
    rnd = random.Random(args.seed)
    work_p = Path(str(args.out) + ".work.json")
    work = json.loads(work_p.read_text(encoding="utf-8")) if work_p.exists() else {"topics": [], "trees": [], "rejected": [], "reasons": {}}

    # stage 1: topics
    want = int(args.n * 1.6)
    tries = 0
    ext_topics = [t["topic"] for t in ext if "topic" in t]
    while len(work["topics"]) < want and tries < 120:
        offpeak()
        cat = CATS[tries % len(CATS)]
        tries += 1
        have = ext_topics + work["topics"]
        out = call("List 40 different everyday things that two people might work on together with a voice assistant's help (planning, choosing, writing, "
                   "organising, checking, scheduling), in the area of " + cat + ". Noun phrases of two to five words, lower case, beginning with 'a', 'an', "
                   "'the' or a verb in -ing form, one per line, no numbering. Do not repeat or closely paraphrase any of these: " + "; ".join(rnd.sample(have, min(len(have), 250))))
        hs = set(have)
        for line in out.splitlines():
            x = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip().lower().rstrip(".")
            if 2 <= len(words(x)) <= 7 and x not in hs:
                work["topics"].append(x)
                hs.add(x)
        work_p.write_text(json.dumps(work, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"topics: {len(work['topics'])} (after {cat}); tokens in {usage['in']} out {usage['out']}", flush=True)

    # stage 2: trees
    def note(t):
        w = t["written"]
        for k in EVENTS:
            ev_count[norm(w[k])] += 1
        for k in ["question", "asst_ans", "other_ans", "note"]:
            seen.add(norm(w[k]))

    for t in work["trees"]:
        note(t)
    used = {t["topic"] for t in work["trees"]} | set(work["rejected"])
    queue = [t for t in work["topics"] if t not in used]
    rounds = 0
    while len(work["trees"]) < args.n and queue and rounds < 400:
        rounds += 1
        offpeak()
        jobs = []
        for _ in range(args.workers):
            batch, queue = queue[: args.batch], queue[args.batch:]
            if not batch:
                break
            spec = [{"topic": t, "other": {"name": rnd.choice(NAMES), "relation": rnd.choice(RELATIONS)}} for t in batch]
            used_ev = sorted(ev_count)
            used_ev = rnd.sample(used_ev, min(len(used_ev), 80)) + rnd.sample(ext_events, min(len(ext_events), 40))
            prompt = (RULES + "\nalready used: " + json.dumps(used_ev, ensure_ascii=False) + "\n\nNow write the scripts for these topics. Answer with a JSON array of " +
                      str(len(spec)) + " objects in the same order, nothing else.\n" + "\n".join(json.dumps({"topic": s["topic"]}, ensure_ascii=False) for s in spec))
            jobs.append((spec, prompt))
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            outs = list(ex.map(lambda sp_pr: _safe(call, sp_pr[1]), jobs))
        for (spec, _), out in zip(jobs, outs):
            try:
                arr = json.loads(re.search(r"\[.*\]", out, re.S).group(0))
            except Exception as e:  # noqa: BLE001
                print("  batch failed:", type(e).__name__, str(out)[:100].replace("\n", " "), flush=True)
                queue += [s["topic"] for s in spec]
                continue
            for sp, sc in zip(spec, arr):
                sc = sc if isinstance(sc, dict) else {}
                why = check(sc, seen, all_names, forbidden, ev_count)
                if why:
                    work["rejected"].append(sp["topic"])
                    work["reasons"][why.split(" used ")[0]] = work["reasons"].get(why.split(" used ")[0], 0) + 1
                    continue
                row = assemble("", sp, sc, rnd)
                work["trees"].append(row)
                note(row)
        work_p.write_text(json.dumps(work, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"trees kept {len(work['trees'])}, rejected {len(work['rejected'])}, topics left {len(queue)}; calls {usage['calls']}, tokens in {usage['in']} out {usage['out']}", flush=True)

    trees = work["trees"][: args.n]
    for i, t in enumerate(trees, 1):
        t["id"] = "%s%04d" % (args.prefix, i)
    n_lines = sum(len([x for x in t["prefix"] if "text" in x]) + sum(len([x for x in lf if "text" in x]) for lf in t["leaves"].values()) for t in trees)
    head = {"_meta": {"version": Path(args.out).stem, "date": time.strftime("%Y-%m-%d"), "written_by": j["model"], "script": "synth/scripts/gen_context_trees.py",
                      "design": "design/dialogue_test.md section 41", "seed": args.seed, "temperature": args.temperature, "excluded": list(args.test) + list(args.exclude),
                      "n_trees": len(trees), "n_leaves": 6 * len(trees), "user_and_other_lines_before_sharing": n_lines, "assistant_recordings": len(ASSISTANT_LINES) * len(trees),
                      "event_repeats_max": max(ev_count.values()) if ev_count else 0, "rejected": len(work["rejected"]), "reject_reasons": work["reasons"],
                      "tags": "after every line of the user and of the other person: me = the assistant should take the floor now, other = it should not",
                      "note": "training scripts; no topic, sentence, other-person name or addressee wording shared with the excluded test files; checked mechanically, not read one by one"}}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for t in trees:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"{len(trees)} trees -> {args.out}; rejected {len(work['rejected'])} {work['reasons']}; calls {usage['calls']}, tokens in {usage['in']} out {usage['out']}")


def _safe(fn, x):
    try:
        return fn(x)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        return "ERROR " + type(e).__name__ + ": " + str(e)[:200]


if __name__ == "__main__":
    main()
