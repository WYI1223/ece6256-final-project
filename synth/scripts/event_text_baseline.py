#!/usr/bin/env python3
"""Text-only baseline for the dialogue test (design/dialogue_test.md, section 17): how well do the WORDS of the event line
alone tell an interruption (addressed to the assistant) from side-talk (addressed to the other person)?

A logistic regression on binary unigram + bigram features of the event line, fit on the training scripts
(synth/events/dialogue_train_v1.jsonl) and tested on the test scripts (synth/events/dialogue_v1.jsonl); also 5-fold
cross-validation inside the training scripts (folds by script). No audio, no model: this is a reference for what the
300 training scripts can teach from wording alone, next to the LoRA and the hidden-state probe.

  python -I synth/scripts/event_text_baseline.py [--md OUT.md]
numpy only.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KINDS = ["int", "st_unrelated", "st_related"]


def load(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "events" in r:
            rows.append(r)
    return rows


def toks(text):
    w = re.findall(r"[a-z']+", text.lower())
    return w + [a + "_" + b for a, b in zip(w, w[1:])]


def items(rows, drop_opener):
    out = []
    for r in rows:
        ev = r["events"]
        if drop_opener:  # remove the words the three lines of a script share at the start
            ws = {k: re.findall(r"[a-z']+", ev[k].lower()) for k in KINDS}
            n = 0
            while all(len(ws[k]) > n for k in KINDS) and len({ws[k][n] for k in KINDS}) == 1:
                n += 1
            feats = {k: ws[k][n:] + [a + "_" + b for a, b in zip(ws[k][n:], ws[k][n + 1:])] for k in KINDS}
        else:
            feats = {k: toks(ev[k]) for k in KINDS}
        for k in KINDS:
            out.append((r["id"], k, feats[k]))
    return out


def fit_predict(train, test, l2=1.0, steps=600, lr=0.5, min_df=2):
    df = {}
    for _, _, f in train:
        for t in set(f):
            df[t] = df.get(t, 0) + 1
    vocab = {t: i for i, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}

    def mat(items_):
        x = np.zeros((len(items_), len(vocab) + 1), dtype=np.float32)
        x[:, -1] = 1.0
        for i, (_, _, f) in enumerate(items_):
            for t in f:
                j = vocab.get(t)
                if j is not None:
                    x[i, j] = 1.0
        return x

    xa, xb = mat(train), mat(test)
    y = np.array([1.0 if k == "int" else 0.0 for _, k, _ in train], dtype=np.float32)
    sw = np.where(y == 1, 1.0, 0.5).astype(np.float32)  # one interruption, two side-talk lines per script
    w = np.zeros(xa.shape[1], dtype=np.float32)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-xa @ w))
        g = xa.T @ ((p - y) * sw) / sw.sum()
        g[:-1] += l2 * w[:-1] / len(y)
        w -= lr * g
    return xb @ w, vocab, w


def auc(scores, labels):
    s, l = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    pos, neg = s[l], s[~l]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def report(test, scores, n_boot=2000, seed=0):
    by = {}
    for (sid, k, _), s in zip(test, scores):
        by.setdefault(sid, {})[k] = float(s)
    ids = sorted(by)
    rnd = random.Random(seed)

    def stat(sel, neg_kinds):
        sc = [by[i]["int"] for i in sel] + [by[i][k] for i in sel for k in neg_kinds]
        lb = [1] * len(sel) + [0] * (len(sel) * len(neg_kinds))
        return auc(sc, lb)

    def within(sel, k):  # share of scripts in which the interruption scores above that script's side-talk line
        return sum((by[i]["int"] > by[i][k]) + 0.5 * (by[i]["int"] == by[i][k]) for i in sel) / len(sel)

    out = {}
    for name, fn in [("AUC, int vs both side-talk lines", lambda s: stat(s, ["st_unrelated", "st_related"])),
                     ("AUC, int vs unrelated side-talk", lambda s: stat(s, ["st_unrelated"])),
                     ("AUC, int vs related side-talk", lambda s: stat(s, ["st_related"])),
                     ("within script: int above unrelated", lambda s: within(s, "st_unrelated")),
                     ("within script: int above related", lambda s: within(s, "st_related"))]:
        m = fn(ids)
        bs = sorted(fn([ids[rnd.randrange(len(ids))] for _ in ids]) for _ in range(n_boot))
        out[name] = (m, bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot)])
    return out, len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "synth/events/dialogue_train_v1.jsonl"))
    ap.add_argument("--test", default=str(ROOT / "synth/events/dialogue_v1.jsonl"))
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    tr_rows, te_rows = load(args.train), load(args.test)
    L = ["# Dialogue test: what the words of the event line alone can tell", "",
         f"Logistic regression on binary unigram + bigram features of the event line (numpy; L2; features seen in at least 2 "
         f"training lines). Label: interruption = 1, side-talk = 0. Train: {len(tr_rows)} training scripts "
         f"(`{Path(args.train).name}`, written by DeepSeek); test: {len(te_rows)} test scripts (`{Path(args.test).name}`, written by "
         f"hand). 95% intervals: bootstrap over scripts. \"Without the shared opening\": the words the three lines of a script "
         f"share at the start are removed first.", ""]
    top = None
    for title, drop in [("Full event line", False), ("Without the shared opening", True)]:
        tr, te = items(tr_rows, drop), items(te_rows, drop)
        ids = sorted({i for i, _, _ in tr})
        random.Random(0).shuffle(ids)
        cv_items, cv_scores = [], []
        for f in range(5):
            hold = set(ids[f::5])
            a = [x for x in tr if x[0] not in hold]
            b = [x for x in tr if x[0] in hold]
            s, _, _ = fit_predict(a, b)
            cv_items += b
            cv_scores += list(s)
        cv, ncv = report(cv_items, cv_scores)
        s, vocab, w = fit_predict(tr, te)
        tt, nte = report(te, s)
        if not drop:
            inv = {i: t for t, i in vocab.items()}
            order = np.argsort(w[:-1])
            top = ([inv[i] for i in order[::-1][:15]], [inv[i] for i in order[:15]])
        L += [f"## {title}", "", f"| reading | training scripts, 5-fold by script (n = {ncv}) | test scripts (n = {nte}) |", "|---|---|---|"]
        for k in cv:
            L.append(f"| {k} | {cv[k][0]:.2f} [{cv[k][1]:.2f}, {cv[k][2]:.2f}] | {tt[k][0]:.2f} [{tt[k][1]:.2f}, {tt[k][2]:.2f}] |")
        L.append("")
    L += ["Strongest features of the full-line model (fit on all training scripts): towards interruption: " + ", ".join(f"`{t}`" for t in top[0])
          + "; towards side-talk: " + ", ".join(f"`{t}`" for t in top[1]) + ".", ""]
    text = "\n".join(L)
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
