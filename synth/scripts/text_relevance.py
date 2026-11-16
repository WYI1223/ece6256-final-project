"""Relevance baseline: is the new utterance about what was just being said?

No model, no API. For each test event, the TF-IDF cosine between the overlapping
utterance (side-talk or interruption) and the preceding dialogue, plus one rule
for requests that carry no topic words ("could you repeat that?").

    python -I synth/scripts/text_relevance.py                # gold text of the event
    python -I synth/scripts/text_relevance.py --asr          # Whisper transcript of the rendered event
    python -I synth/scripts/text_relevance.py --md out.md    # also write the table

Inputs (all in the repo): synth/index/test.jsonl (dialogues, used for the IDF and
the context), synth/events/test_v0.jsonl (event texts), synth/results/tts_test_v0_check.csv
(Whisper base.en transcripts of the same-voice renders, column `asr`).

The context is gold text in both modes: in a deployed system the assistant's side
would come from Moshi's own text stream and the user's earlier turns from an ASR.
"""
import argparse
import collections
import csv
import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPEAT = re.compile(
    r"repeat|say that again|say that one more|last part|didn't catch|did not catch|come again|pardon|"
    r"one more time|what was that|missed that|what did you (just )?say|go back to",
    re.I,
)
NEG = ["side_talk_plain", "side_talk_vocative", "neutral"]
POS = ["interrupt", "interrupt_vocative"]


def tok(s):
    return re.findall(r"[a-z']+", s.lower())


def auc(pos, neg):
    s = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", action="store_true", help="use the Whisper transcript of the rendered event")
    ap.add_argument("--turns", type=int, default=8, help="dialogue turns of context before the event")
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    idx = {}
    for line in open(os.path.join(ROOT, "synth/index/test.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        if "id" in d:
            idx[d["id"]] = d
    events = [json.loads(l) for l in open(os.path.join(ROOT, "synth/events/test_v0.jsonl"), encoding="utf-8")]
    events = [e for e in events if "event_id" in e]

    asr = {}
    if a.asr:
        for r in csv.DictReader(open(os.path.join(ROOT, "synth/results/tts_test_v0_check.csv"), encoding="utf-8")):
            if r["voice"] == "same":
                asr[(r["event_id"], r["key"])] = r["asr"]

    docs = [tok(u["text"]) for d in idx.values() for u in d["utterances"]]
    n_docs = len(docs)
    df = collections.Counter(w for d in docs for w in set(d))

    def vec(words, use_idf):
        c = collections.Counter(words)
        return {w: n * ((math.log((n_docs + 1) / (df.get(w, 0) + 1)) + 1) if use_idf else 1.0) for w, n in c.items()}

    def cos(x, y):
        if not x or not y:
            return 0.0
        num = sum(v * y.get(w, 0.0) for w, v in x.items())
        return num / (math.sqrt(sum(v * v for v in x.values())) * math.sqrt(sum(v * v for v in y.values())))

    def text(e, k):
        return asr.get((e["event_id"], k), e["texts"][k]) if a.asr else e["texts"][k]

    def context(e):
        d = idx[e["dialogue"]]
        prev = [x["text"] for x in d["utterances"] if x["idx"] < e["slot"]["utt"]]
        return " ".join(prev[-a.turns:]) + " " + e.get("assistant_words_before_event", "")

    out = []
    src = "Whisper transcript of the event" if a.asr else "gold text of the event"
    out.append(f"# Relevance baseline ({src}; {len(events)} events; context = last {a.turns} turns + the assistant's words so far)\n")
    out.append("AUC = P(score of an interruption > score of a side-talk line), 0.5 is chance. "
               "`repeat-type` = interruptions matched by the repeat rule, which share no topic words with the context.\n")
    out.append("| score | negative class | AUC, all | AUC, interruptions with topic words | AUC, repeat-type |")
    out.append("|---|---|---|---|---|")

    rep = [bool(REPEAT.search(text(e, "interrupt"))) for e in events]
    scores = {}
    for use_idf in (False, True):
        sc = {k: [] for k in NEG + POS}
        for e in events:
            cv = vec(tok(context(e)), use_idf)
            for k in NEG + POS:
                sc[k].append(cos(vec(tok(text(e, k)), use_idf), cv))
        scores[use_idf] = sc
        for neg in NEG:
            p = sc["interrupt"]
            out.append(f"| {'TF-IDF cosine' if use_idf else 'raw term-frequency cosine'} | `{neg}` | {auc(p, sc[neg]):.2f} | "
                       f"{auc([s for s, r in zip(p, rep) if not r], sc[neg]):.2f} | {auc([s for s, r in zip(p, rep) if r], sc[neg]):.2f} |")

    sc = scores[True]

    def gated(e, k, s):
        return 1.0 if REPEAT.search(text(e, k)) else s

    out.append(f"\nRepeat rule fires on {sum(rep)} / {len(events)} plain interruptions, "
               f"{sum(bool(REPEAT.search(text(e, 'side_talk_plain'))) for e in events)} plain side-talk lines, "
               f"{sum(bool(REPEAT.search(text(e, 'neutral'))) for e in events)} neutral lines.\n")
    out.append("## Repeat rule + TF-IDF cosine\n")
    out.append("| positive | negative | AUC |")
    out.append("|---|---|---|")
    g = {k: [gated(e, k, s) for e, s in zip(events, sc[k])] for k in NEG + POS}
    for pos in POS:
        for neg in NEG:
            out.append(f"| `{pos}` | `{neg}` | {auc(g[pos], g[neg]):.2f} |")
    out.append("\n## As a gate: let the utterance through to the assistant when the score is above the threshold\n")
    out.append("| threshold | `interrupt` passed | `side_talk_plain` passed | Sep (points) | `neutral` passed |")
    out.append("|---|---|---|---|---|")
    n = len(events)
    for th in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
        tp = 100 * sum(x > th for x in g["interrupt"]) / n
        fp = 100 * sum(x > th for x in g["side_talk_plain"]) / n
        fn = 100 * sum(x > th for x in g["neutral"]) / n
        out.append(f"| {th:.2f} | {tp:.0f}% | {fp:.0f}% | {tp - fp:+.0f} | {fn:.0f}% |")
    out.append("\nThe thresholds are read off the test events themselves; a held-out threshold would need the validation events.")

    s = "\n".join(out)
    print(s)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(s + "\n")


if __name__ == "__main__":
    main()
