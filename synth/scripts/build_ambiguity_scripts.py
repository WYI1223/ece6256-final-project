#!/usr/bin/env python3
"""Turn the paired ambiguity sentences (synth/events/ambiguity_c1_v0.jsonl, kanban C1 / P13) into the scripts the dialogue
pipeline plays (design/dialogue_test.md section 22).

Each pair has one event sentence and two contexts that differ only in the user's second line (and, for the 32 "recent
addressee" pairs, in who answers it): context A = the user names the assistant, context B = the user names the other person
in the room. The assistant's own lines of the source file are dropped: Moshi speaks for itself. What is kept per pair, as
lines for tts_events.py --dialogue (user voice) and the other person's line (other voice, key rep_amb):

    {"id": <event_id>, "topic", "third_party": {"name", "relation"}, "category", "context_cue",
     "names": {"assistant": "Aster", "user": "Riley"},
     "lines": {"turn1": <the user's first line, identical in both contexts>,
               "turn2_a": <context A's second user line>, "turn2_b": <context B's second user line>,
               "ev_amb": <the event sentence, identical in both contexts>},
     "replies": {"amb": <the other person's line: context B's answer; for the 8 "announced" pairs the note read in both contexts>},
     "arms": {"ctx_me": {"turn2": "turn2_a", "reply": <bool>}, "ctx_other": {"turn2": "turn2_b", "reply": true}}}

"ctx_me" plays the other person's line only in the announced pairs (there the other person reads the note in both
contexts); "ctx_other" always does. The source file's structure is checked on the way (identical first lines and event
sentences, who speaks the fourth turn, the announced pairs' identical notes); any violation stops the conversion.

  python -I synth/scripts/build_ambiguity_scripts.py --src synth/events/ambiguity_c1_v0.jsonl --out synth/events/ambiguity_v0_scripts.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CTX = {"ctx_me": "interrupt", "ctx_other": "side_talk_plain"}      # arm -> the source file's context key


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def convert(rows: list[dict]) -> tuple[list[dict], list[str]]:
    out, problems = [], []
    for r in rows:
        a, b = r["contexts"]["interrupt"], r["contexts"]["side_talk_plain"]
        ta, tb = a["turns"], b["turns"]
        pid = r["event_id"]
        if len(ta) != 4 or len(tb) != 4:
            problems.append(f"{pid}: {len(ta)} / {len(tb)} turns, expected 4")
            continue
        if [t["speaker"] for t in ta[:3]] != ["user", "assistant", "user"] or [t["speaker"] for t in tb[:3]] != ["user", "assistant", "user"]:
            problems.append(f"{pid}: the first three turns are not user / assistant / user")
        if ta[0]["text"] != tb[0]["text"]:
            problems.append(f"{pid}: the first user line differs between the contexts")
        if r["texts"]["interrupt"] != r["texts"]["side_talk_plain"]:
            problems.append(f"{pid}: the event sentence differs between the contexts")
        if tb[3]["speaker"] != "third_party":
            problems.append(f"{pid}: context B's fourth turn is {tb[3]['speaker']}, not the other person")
        announced = r["context_cue"] == "announced_next_addressee"
        if announced:
            if ta[3]["speaker"] != "third_party" or ta[3]["text"] != tb[3]["text"]:
                problems.append(f"{pid}: announced pair without the same note read by the other person in both contexts")
        elif ta[3]["speaker"] != "assistant":
            problems.append(f"{pid}: context A's fourth turn is {ta[3]['speaker']}, not the assistant")
        if a.get("target_addressee") != "assistant" or b.get("target_addressee") != "third_party":
            problems.append(f"{pid}: target_addressee not assistant / third_party")
        third = r["third_party"]["name"]
        if third not in tb[2]["text"]:
            problems.append(f"{pid}: context B's second line does not name {third}")
        if r["assistant_name"] not in ta[2]["text"]:
            problems.append(f"{pid}: context A's second line does not name {r['assistant_name']}")
        out.append({"id": pid, "topic": r["topic"], "third_party": dict(r["third_party"]), "category": r["category"],
                    "context_cue": r["context_cue"], "names": {"assistant": r["assistant_name"], "user": r["user_name"]},
                    "lines": {"turn1": ta[0]["text"], "turn2_a": ta[2]["text"], "turn2_b": tb[2]["text"], "ev_amb": r["texts"]["interrupt"]},
                    "replies": {"amb": tb[3]["text"]},
                    "arms": {"ctx_me": {"turn2": "turn2_a", "reply": bool(announced)}, "ctx_other": {"turn2": "turn2_b", "reply": True}},
                    "review_status": r.get("review_status")})
    return out, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="synth/events/ambiguity_c1_v0.jsonl")
    ap.add_argument("--out", default="synth/events/ambiguity_v0_scripts.jsonl")
    args = ap.parse_args()
    rows = load_jsonl(args.src)
    meta = rows[0]["_meta"] if rows and set(rows[0]) == {"_meta"} else {}
    recs = [r for r in rows if "event_id" in r]
    scripts, problems = convert(recs)
    for p in problems:
        print("PROBLEM", p)
    if problems:
        raise SystemExit(f"{len(problems)} problems; nothing written")
    n_lines = sum(len(s["lines"]) for s in scripts) + sum(len(s["replies"]) for s in scripts)
    head = {"_meta": {"version": Path(args.out).stem, "source": args.src, "source_version": meta.get("version"), "source_date": meta.get("date"),
                      "design": "design/dialogue_test.md section 22", "n_pairs": len(scripts), "n_tts_lines": n_lines,
                      "arms": {"ctx_me": "context A: the user's second line names the assistant", "ctx_other": "context B: the user's second line names the other person, who answers"},
                      "note": "The source's assistant lines are dropped (Moshi speaks for itself). The review status of the sentences is carried per script."}}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for s in scripts:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    cues = Counter(s["context_cue"] for s in scripts)
    print(f"{len(scripts)} pairs -> {args.out}; {n_lines} lines to render ({sum(len(s['lines']) for s in scripts)} user, "
          f"{sum(len(s['replies']) for s in scripts)} other person); cues {dict(cues)}; "
          f"ctx_me plays the other person's line in {sum(s['arms']['ctx_me']['reply'] for s in scripts)} pairs")


if __name__ == "__main__":
    main()
