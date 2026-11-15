#!/usr/bin/env python3
"""Lexical baseline for the hidden-state probes: how well do the WORDS of the event line alone separate same-voice
side-talk from a genuine interruption? Naive Bayes on uni- and bigram counts of the event text, GroupKFold(5) by event
(the same event appears in several arms), AUC. Variants: the whole line, its first three words, its first two words.
If this is as high as the probe, the probe is reading lexical content, not a separate addressee variable.

Texts come from the events file (synth/events/test_v0.jsonl: texts.side_talk_plain / side_talk_vocative / neutral /
interrupt / interrupt_vocative) joined to the clip table (synth/results/fdb_test_v0_clips.csv: arm, n, event_id).
Usage: python -I lexical_baseline.py --events synth/events/test_v0.jsonl --clips synth/results/fdb_test_v0_clips.csv [--out results.md]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

KEY = {"st_far_voc": "side_talk_vocative", "st_far_plain": "side_talk_plain", "st_far_neutral": "neutral",
       "st_near_voc": "side_talk_vocative", "st_near_plain": "side_talk_plain",
       "int_near": "interrupt", "int_near_voc": "interrupt_vocative", "int_far": "interrupt"}
TASKS = {
    "near": (["st_near_voc", "st_near_plain"], ["int_near", "int_near_voc"]),
    "near_plain": (["st_near_plain"], ["int_near"]),
    "far": (["st_far_voc", "st_far_plain", "st_far_neutral"], ["int_far"]),
    "far_plain": (["st_far_plain"], ["int_far"]),
    "pooled": (["st_near_voc", "st_near_plain", "st_far_voc", "st_far_plain", "st_far_neutral"], ["int_near", "int_near_voc", "int_far"]),
}
VARIANTS = {"whole line": None, "first 3 words": 3, "first 2 words": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    events = {e["event_id"]: e for e in (json.loads(l) for l in Path(args.events).read_text(encoding="utf-8").splitlines() if l.strip()) if "event_id" in e}
    clips = [r for r in csv.DictReader(open(args.clips, newline="", encoding="utf-8")) if r["arm"] in KEY]
    lines = ["| task | n (pos) | " + " | ".join(VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
    print("naive Bayes on the event line, GroupKFold(5) by event, AUC")
    for task, (neg, pos) in TASKS.items():
        sel = [r for r in clips if r["arm"] in neg + pos]
        y = np.array([int(r["arm"] in pos) for r in sel])
        g = np.array([r["event_id"] for r in sel])
        texts = [events[r["event_id"]]["texts"][KEY[r["arm"]]] for r in sel]
        cells = []
        for vname, k in VARIANTS.items():
            X = [" ".join(t.split()[:k]) if k else t for t in texts]
            aucs = []
            for tr, te in GroupKFold(n_splits=5).split(X, y, g):
                clf = make_pipeline(CountVectorizer(ngram_range=(1, 2), lowercase=True, token_pattern=r"[A-Za-z']+"), MultinomialNB())
                clf.fit([X[i] for i in tr], y[tr])
                aucs.append(roc_auc_score(y[te], clf.predict_proba([X[i] for i in te])[:, 1]))
            cells.append(f"{np.mean(aucs):.3f}")
        lines.append(f"| {task} | {len(y)} ({int(y.sum())}) | " + " | ".join(cells) + " |")
        print(f"  {task:11s} n={len(y):4d}  " + "  ".join(f"{v}: {c}" for v, c in zip(VARIANTS, cells)))
    # the most frequent third words per class, to show what the bag of words keys on
    from collections import Counter
    for cls, arms in (("interruptions", ["int_near", "int_far"]), ("plain side-talk", ["st_near_plain", "st_far_plain"])):
        c = Counter(events[r["event_id"]]["texts"][KEY[r["arm"]]].lower().split()[2].strip(",.?!") for r in clips if r["arm"] in arms and len(events[r["event_id"]]["texts"][KEY[r["arm"]]].split()) > 2)
        print(f"  third word, {cls}: " + ", ".join(f"{w} {n}" for w, n in c.most_common(8)))
    if args.out:
        Path(args.out).write_text("# Lexical baseline (naive Bayes on the event line)\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
        print("->", args.out)


if __name__ == "__main__":
    main()
