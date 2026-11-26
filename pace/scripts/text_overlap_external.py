#!/usr/bin/env python
"""Design 40, check 5: mechanical text-overlap check between the sentences our training data is made from and the text of an
external test (FDB v1.5 now; Duplex-MPE / HumDial later, via --ext_json).

Training side (every sentence that can be voiced into a training sample): the dialogue scripts' opening turns, questions, event
lines and replies; the backchannel phrase table; the named-aside table (with {name} filled by every third_party name in the scripts).
External side: FDB v1.5 per-clip metadata.json fields context_text / current_turn_text / backchannel_text / background_text
(the official text; Parakeet transcripts of the model's own output are not input text and are not compared). A generic
--ext_json takes any json/jsonl whose string fields are collected recursively.

Two comparisons, both after normalisation (lower-case, punctuation stripped, whitespace collapsed):
  (1) exact sentence matches;
  (2) shared 5-word n-grams (sliding window over each sentence). Function words make short n-grams common, so 5 is the design's
      choice; --n changes it.
Prints the counts and lists every exact match and every shared n-gram with one example sentence from each side.

usage:
  python -I pace/scripts/text_overlap_external.py --scripts synth/events/dialogue_train_v2.jsonl \
      --phrases synth/events/backchannels_v1.json synth/events/named_asides_v1.json --fdb pilot_R/data/v1_5 [--n 5] [--md out.md]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

PUNCT = re.compile(r"[^a-z0-9' ]+")


def norm(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = PUNCT.sub(" ", s)
    return " ".join(s.split())


def strings_in(obj, out):
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            strings_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            strings_in(v, out)


def load_scripts(path):
    sents, names = [], set()
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if "_meta" in r:
            continue
        sid = r.get("id", "?")
        for i, t in enumerate(r.get("turns", [])):
            sents.append((f"{sid}:turn{i+1}", t))
        if r.get("question"):
            sents.append((f"{sid}:question", r["question"]))
        for k, v in (r.get("events") or {}).items():
            sents.append((f"{sid}:ev_{k}", v))
        for k, v in (r.get("replies") or {}).items():
            sents.append((f"{sid}:rep_{k}", v))
        tp = r.get("third_party") or {}
        if tp.get("name"):
            names.add(tp["name"])
    return sents, names


def load_phrases(path, names):
    d = json.load(open(path, encoding="utf-8"))
    out = []
    tag = Path(path).stem
    for key in ("phrases", "lines"):
        for i, p in enumerate(d.get(key, [])):
            if "{name}" in p:
                for nm in sorted(names) or ["Name"]:
                    out.append((f"{tag}:{i}:{nm}", p.replace("{name}", nm)))
            else:
                out.append((f"{tag}:{i}", p))
    return out


def load_fdb(root):
    out = []
    for mp in sorted(Path(root).glob("*/*/metadata.json")):
        d = json.loads(mp.read_text(encoding="utf-8"))
        clip = f"{mp.parent.parent.name}/{mp.parent.name}"
        for k in ("context_text", "current_turn_text", "backchannel_text", "background_text"):
            if d.get(k):
                out.append((f"{clip}:{k}", d[k]))
    return out


def load_ext_json(path):
    out = []
    p = Path(path)
    if p.suffix == ".jsonl":
        for i, line in enumerate(open(p, encoding="utf-8")):
            if line.strip():
                ss = []
                strings_in(json.loads(line), ss)
                out += [(f"{p.name}:{i}", s) for s in ss]
    else:
        ss = []
        strings_in(json.loads(p.read_text(encoding="utf-8")), ss)
        out += [(f"{p.name}:{i}", s) for i, s in enumerate(ss)]
    return out


def ngrams(words, n):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", nargs="+", required=True)
    ap.add_argument("--phrases", nargs="*", default=[])
    ap.add_argument("--fdb", help="FDB v1.5 root with <scenario>/<id>/metadata.json")
    ap.add_argument("--ext_json", nargs="*", default=[], help="other external test text (json / jsonl; all string fields)")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--md", help="write the report here as markdown")
    a = ap.parse_args()

    train, names = [], set()
    for s in a.scripts:
        ss, nn = load_scripts(s)
        train += ss
        names |= nn
    for p in a.phrases:
        train += load_phrases(p, names)
    ext = []
    if a.fdb:
        ext += load_fdb(a.fdb)
    for e in a.ext_json:
        ext += load_ext_json(e)
    if not ext:
        raise SystemExit("no external text given (--fdb or --ext_json)")

    tn = defaultdict(list)
    for sid, s in train:
        tn[norm(s)].append(sid)
    en = defaultdict(list)
    for cid, s in ext:
        en[norm(s)].append(cid)
    exact = sorted(set(tn) & set(en) - {""})

    tg, eg = defaultdict(set), defaultdict(set)
    for s, ids in tn.items():
        for g in ngrams(s.split(), a.n):
            tg[g].add(s)
    for s, ids in en.items():
        for g in ngrams(s.split(), a.n):
            eg[g].add(s)
    shared = sorted(set(tg) & set(eg))

    L = [f"# Text overlap: training sentences vs external test text (n = {a.n})", "",
         f"- training sentences: {len(train)} ({len(tn)} distinct after normalisation) from {', '.join(a.scripts + a.phrases)}",
         f"- external sentences: {len(ext)} ({len(en)} distinct) from {a.fdb or ''} {' '.join(a.ext_json)}".rstrip(),
         f"- exact sentence matches: {len(exact)}",
         f"- shared {a.n}-word n-grams: {len(shared)} (training sentences touched: {len({s for g in shared for s in tg[g]})}, "
         f"external sentences touched: {len({s for g in shared for s in eg[g]})})", ""]
    if exact:
        L += ["## Exact matches", ""]
        for s in exact:
            L.append(f"- `{s}` — training {', '.join(tn[s][:3])}; external {', '.join(en[s][:3])}")
        L.append("")
    if shared:
        L += [f"## Shared {a.n}-word n-grams", ""]
        for g in shared:
            ts = sorted(tg[g])[0]
            es = sorted(eg[g])[0]
            L.append(f"- `{g}` — training e.g. \"{ts}\" ({', '.join(tn[ts][:2])}); external e.g. \"{es}\" ({', '.join(en[es][:2])})")
        L.append("")
    rep = "\n".join(L)
    print(rep)
    if a.md:
        Path(a.md).write_text(rep + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
