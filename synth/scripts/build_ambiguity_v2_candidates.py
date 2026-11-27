#!/usr/bin/env python3
"""Candidates of the sealed third-version same-words pairs (design/dialogue_test.md 42.2), built from the content an independent
sub-agent wrote by hand (synth/events/ambiguity_v2_sealed_raw.json; it saw only the construction of section 38, the six announcement
styles, the 16 reserved names and the counts). The construction is the one of build_ambiguity_v1_candidates.py / _b2.py:
  recent_answerer   turn1 "Aster, help me {task}. {N} is here with me."; A: "Aster, {question}" (Aster answers); B: "{N}, {question}"
                    (N answers with {answer}); the last line follows up the answerer.
  announced         the same turn1; A / B: one of the six styles of the 85 pairs with {N} and {do} (style = item index mod 6); N reads
                    {said} in both contexts; the last line.
The other person's name cycles through RESERVED of gen_context_trees.py (recent: k mod 16, announced: (k + 7) mod 16, as v1).

Mechanical check (42.2): every content field (task, question, answer, do, said, last_line) against every string of every other file in
synth/events/ (training scripts, trees, phrasing tables, the 40 / 85 pairs and their candidates, the dialogue test sets): the whole
sentence (normalised: lower case, words [a-z0-9']) and every 5-word window. Hits are written to labeling/addressee_v2/overlap.md and
returned as a list of (item, field); with --strict the script stops while there are hits (the fields go back to the sub-agent).

  python -I synth/scripts/build_ambiguity_v2_candidates.py [--strict]
  -> synth/events/ambiguity_v2_candidates.jsonl, labeling/addressee_v2/{items_blind.json, KEY.csv, overlap.md}
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EV = REPO / "synth" / "events"
BATCH = {"b1": ("ambiguity_v2_sealed_raw.json", "ambiguity_v2_candidates.jsonl", "addressee_v2", "ambig_s3_", 20261127),
         "b2": ("ambiguity_v2_sealed_raw_b2.json", "ambiguity_v2_candidates_b2.jsonl", "addressee_v2_b2", "ambig_s3b2_", 20261128)}   # b2: the one top-up of 42.2
RAW = EV / BATCH["b1"][0]
RESERVED = [("Paul", "neighbour"), ("Nora", "sister"), ("Ethan", "brother"), ("Clara", "roommate"), ("Victor", "coworker"), ("Iris", "daughter"),
            ("Simon", "son"), ("Alma", "aunt"), ("Jasper", "friend"), ("Lydia", "wife"), ("Marcus", "husband"), ("Tessa", "flatmate"),
            ("Henry", "father"), ("Olga", "housemate"), ("Dana", "partner"), ("Rafael", "cousin")]
# the six announcement styles of the 85 pairs (build_ambiguity_v1_candidates.py STYLES 0-3, _b2.py STYLES 0-1 = styles 4-5)
STYLES = [
    ("{N}, {do}. Aster, my question after that is for you.", "{N}, {do}. My question after that is for you, {N}; Aster, just wait."),
    ("{N}, {do}. Then I'll ask Aster something.", "{N}, {do}. Then I'll ask you something, {N}. Aster, the next one isn't for you."),
    ("{N}, {do}. Aster, be ready, the next question goes to you.", "{N}, {do}. And stay with me, {N}, the next question goes to you, not to Aster."),
    ("{N}, {do}. After that, Aster, I want your answer to one thing.", "{N}, {do}. After that, {N}, I want your answer to one thing. Aster, please stay out of this one."),
    ("{N}, {do}. The question after that is for Aster, not for you, {N}.", "{N}, {do}. The question after that is for you, {N}, not for Aster. Aster, don't answer it."),
    ("{N}, {do}. Aster, you answer the next question; {N}, you just read.", "{N}, {do}. {N}, you answer the next question too; Aster, stay quiet for this one."),
]
DERIVED = ("ambiguity_v2_sealed_scripts", "ambiguity_v2_sealed_bsd", "ambiguity_v2_sealed_libri")   # the selected set itself (select_ambiguity_v2.py)
SKIP = {BATCH["b1"][0], BATCH["b1"][1]}   # set per batch in main(): the batch's own raw and candidates


def words(s: str) -> list:
    return re.findall(r"[a-z0-9']+", s.lower())


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)


def corpus():
    """Sentences and 5-word windows of every other json / jsonl file in synth/events/, with the file each came from."""
    sents, grams = defaultdict(set), defaultdict(set)
    for p in sorted(EV.iterdir()):
        if p.name in SKIP or p.name.startswith(DERIVED) or not p.is_file() or p.suffix not in (".json", ".jsonl"):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        objs = []
        if p.suffix == ".jsonl":
            for line in txt.splitlines():
                line = line.strip()
                if line:
                    try:
                        objs.append(json.loads(line))
                    except json.JSONDecodeError:
                        objs.append(line)
        else:
            try:
                objs.append(json.loads(txt))
            except json.JSONDecodeError:
                objs.append(txt)
        for s in strings(objs):
            for piece in re.split(r"(?<=[.?!;])\s+", s):
                w = words(piece)
                if w:
                    sents[" ".join(w)].add(p.name)
            w = words(s)
            for i in range(len(w) - 4):
                grams[" ".join(w[i:i + 5])].add(p.name)
    return sents, grams


def build(raw: dict, off_r: int = 0, off_a: int = 0, prefix: str = "ambig_s3_"):
    pairs = []
    for k0, it in enumerate(raw["recent_answerer"]):
        k = k0 + off_r
        n, rel = RESERVED[k % len(RESERVED)]
        pairs.append({"topic": it["task"], "third_party": {"name": n, "relation": rel}, "category": "follow_up", "context_cue": "recent_answerer",
                      "names": {"assistant": "Aster", "user": "Riley"},
                      "lines": {"turn1": f"Aster, help me {it['task']}. {n} is here with me.", "turn2_a": "Aster, " + it["question"],
                                "turn2_b": f"{n}, " + it["question"], "ev_amb": it["last_line"]},
                      "replies": {"amb": it["answer"]}, "arms": {"ctx_me": {"turn2": "turn2_a", "reply": False}, "ctx_other": {"turn2": "turn2_b", "reply": True}},
                      "raw": {"kind": "recent_answerer", "index": k0}})
    for k0, it in enumerate(raw["announced_next_addressee"]):
        k = k0 + off_a
        n, rel = RESERVED[(k + 7) % len(RESERVED)]
        a, b = STYLES[k % len(STYLES)]
        pairs.append({"topic": it["task"], "third_party": {"name": n, "relation": rel}, "category": "question", "context_cue": "announced_next_addressee",
                      "names": {"assistant": "Aster", "user": "Riley"},
                      "lines": {"turn1": f"Aster, help me {it['task']}. {n} is here with me.", "turn2_a": a.format(N=n, do=it["do"]),
                                "turn2_b": b.format(N=n, do=it["do"]), "ev_amb": it["last_line"]},
                      "replies": {"amb": it["said"]}, "arms": {"ctx_me": {"turn2": "turn2_a", "reply": True}, "ctx_other": {"turn2": "turn2_b", "reply": True}},
                      "announce_style": k % len(STYLES), "raw": {"kind": "announced_next_addressee", "index": k0}})
    for i, p in enumerate(pairs, 1):
        p["id"] = f"{prefix}{i:03d}"
        p["review_status"] = "sub_agent_hand_written_2026-11-27_pending_annotators"
    return pairs


def check(raw: dict):
    sents, grams = corpus()
    hits = []
    for kind, fields in (("recent_answerer", ("task", "question", "answer", "last_line")), ("announced_next_addressee", ("task", "do", "said", "last_line"))):
        for k, it in enumerate(raw[kind]):
            for f in fields:
                w = words(it[f])
                whole = " ".join(w)
                if whole in sents:
                    hits.append((kind, k, f, "sentence", whole, sorted(sents[whole])[:3]))
                    continue
                for i in range(len(w) - 4):
                    g = " ".join(w[i:i + 5])
                    if g in grams:
                        hits.append((kind, k, f, "5-gram", g, sorted(grams[g])[:3]))
                        break
    own = defaultdict(list)          # within the set: tasks and last lines must be unique
    for kind in ("recent_answerer", "announced_next_addressee"):
        for k, it in enumerate(raw[kind]):
            own[("task", " ".join(words(it["task"])))].append((kind, k))
            own[("last_line", " ".join(words(it["last_line"])))].append((kind, k))
    for (f, v), where in own.items():
        if len(where) > 1:
            for kind, k in where[1:]:
                hits.append((kind, k, f, "repeated within the set", v, [f"{a}[{b}]" for a, b in where[:1]]))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="stop (exit 2) while any field collides")
    ap.add_argument("--batch", default="b1", choices=sorted(BATCH))
    args = ap.parse_args()
    global RAW
    raw_name, cand_name, lab, prefix, shuffle_seed = BATCH[args.batch]
    RAW = EV / raw_name
    SKIP.clear()
    SKIP.update({raw_name, cand_name})
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    off_r = off_a = 0
    if args.batch != "b1":       # names and styles continue the first batch's cycle
        b1 = json.loads((EV / BATCH["b1"][0]).read_text(encoding="utf-8"))
        off_r, off_a = len(b1["recent_answerer"]), len(b1["announced_next_addressee"])
    hits = check(raw)
    d = REPO / "labeling" / lab
    d.mkdir(parents=True, exist_ok=True)
    L = ["# Sealed third-version pairs: mechanical overlap check (design 42.2)", "",
         f"Fields of `{RAW.name}` against every other json / jsonl in `synth/events/` (whole sentence, normalised; 5-word windows).", "",
         f"**{len(hits)} hits.**", "", "| kind | index | field | hit | text | in |", "|---|---|---|---|---|---|"]
    for kind, k, f, how, txt, where in hits:
        L.append(f"| {kind} | {k} | {f} | {how} | {txt} | {', '.join(where)} |")
    (d / "overlap.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"overlap: {len(hits)} hits -> {d / 'overlap.md'}")
    if hits and args.strict:
        raise SystemExit(2)
    pairs = build(raw, off_r, off_a, prefix)
    meta = {"_meta": {"version": "ambiguity_v2_candidates" + ("" if args.batch == "b1" else "_" + args.batch), "batch": args.batch, "date": "2026-11-27", "design": "design/dialogue_test.md section 42.2",
                      "written_by": "an independent sub-agent, by hand (no API); construction and names applied by this script",
                      "n_pairs": len(pairs), "kinds": {"recent_answerer": len(raw["recent_answerer"]), "announced_next_addressee": len(raw["announced_next_addressee"])},
                      "overlap_hits": len(hits)}}
    (EV / cand_name).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [meta] + pairs) + "\n", encoding="utf-8", newline="\n")
    items = []
    for p in pairs:
        n = p["third_party"]["name"]
        for arm in ("ctx_me", "ctx_other"):
            lines = [["用户", p["lines"]["turn1"]], ["", "助手回答了"], ["用户", p["lines"][p["arms"][arm]["turn2"]]]]
            lines.append([n, p["replies"]["amb"]] if p["arms"][arm]["reply"] else ["", "助手回答了"])
            items.append({"pair": p["id"], "arm": arm, "asst": "Aster", "other": n, "rel": p["third_party"]["relation"], "lines": lines, "ev": p["lines"]["ev_amb"]})
    random.Random(shuffle_seed).shuffle(items)
    with open(d / "KEY.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "pair", "arm", "context_cue"])
        for i, it in enumerate(items, 1):
            w.writerow([i, it["pair"], it["arm"], next(p["context_cue"] for p in pairs if p["id"] == it["pair"])])
    blind = [{"i": i, "asst": it["asst"], "other": it["other"], "rel": it["rel"], "lines": it["lines"], "ev": it["ev"]} for i, it in enumerate(items, 1)]
    (d / "items_blind.json").write_text(json.dumps(blind, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(len(pairs), "pairs;", len(blind), "items")


if __name__ == "__main__":
    main()
