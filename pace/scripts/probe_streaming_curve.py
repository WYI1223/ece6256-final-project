#!/usr/bin/env python3
"""A running "addressed to me" probability from base Moshi's hidden state, frame by frame (design/dialogue_test.md, section 19).

Uses the dumps of probe_dialogue.py (one npz per clip: layer_16 [steps, D] around the event, text_id, event_start_frame,
event_end_frame) and the FROZEN sentence-mean probe (probe_v1/probe_mean_layers.npz, fitted on the training-side clips).
At frame t inside the event line the feature is the causal mean of the layer-16 states from the event's first frame to t
(nothing after t is used); after the event's end the mean stays the sentence mean. The probe was fitted on whole-sentence
means, so prefixes are out of its training distribution: this is what the existing probe gives when read early, not the
best a streaming probe could do.

Reports, on the test set (60 scripts, int = 1, the two side-talk arms = 0):
  - AUC and the share of interruptions / side-talk lines scored above 0, at fractions of the line heard and at frames
    relative to the line's end;
  - how often Moshi is speaking at the same moments (a word token in the last 5 frames = 0.4 s), per arm: does it stop when
    the user starts, and has it already started again when the line ends.

  python -I pace/scripts/probe_streaming_curve.py --dump DIR/test --model probe_mean_layers.npz [--md OUT.md]
numpy only.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

ARMS = ["int", "st_unrelated", "st_related"]
PAD = {0, 3, -1}


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", default="16")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = np.load(args.model, allow_pickle=True)
    mu, sd, w, b = (m[f"{k}_L{args.layer}"].astype(np.float64) for k in ("mu", "sd", "w", "b"))
    clips = []
    for arm in ARMS:
        for f in sorted((Path(args.dump) / arm).glob("*.npz"), key=lambda p: int(p.stem)):
            z = np.load(f, allow_pickle=True)
            fr, h, tid = z["frame"].astype(int), z[f"layer_{args.layer}"].astype(np.float64), z["text_id"].astype(int)
            e0, e1 = int(z["event_start_frame"]), int(z["event_end_frame"])
            inside = (fr >= e0) & (fr <= e1)
            cs = np.cumsum(np.where(inside[:, None], h, 0.0), axis=0)
            cnt = np.cumsum(inside)
            score = np.full(len(fr), np.nan)
            ok = cnt > 0
            score[ok] = ((cs[ok] / cnt[ok][:, None] - mu) / sd) @ w + float(b)
            word = np.array([t not in PAD for t in tid])
            speaking = np.array([word[max(0, i - 4): i + 1].any() for i in range(len(fr))])
            clips.append({"arm": arm, "n": f.stem, "fr": fr, "e0": e0, "e1": e1, "score": score, "speaking": speaking, "word": word})

    def at(c, frame):
        i = int(np.argmin(np.abs(c["fr"] - frame)))
        return i if abs(int(c["fr"][i]) - frame) <= 1 else None

    def row(name, pick):
        sc = {a: [] for a in ARMS}
        sp = {a: [] for a in ARMS}
        for c in clips:
            i = pick(c)
            if i is None:
                continue
            if not np.isnan(c["score"][i]):
                sc[c["arm"]].append((c["n"], c["score"][i]))
            sp[c["arm"]].append(c["speaking"][i])
        pos = dict(sc["int"])
        negs = [dict(sc[a]) for a in ARMS[1:]]
        ids = sorted(pos)

        def a_of(sel):
            return auc([pos[i] for i in sel], [d[i] for d in negs for i in sel if i in d])
        cell = "–"
        if ids:
            rnd = random.Random(0)
            bs = sorted(a_of([ids[rnd.randrange(len(ids))] for _ in ids]) for _ in range(1000))
            neg_all = [v for d in negs for v in d.values()]
            cell = (f"{a_of(ids):.2f} [{bs[25]:.2f}, {bs[975]:.2f}] | {100 * np.mean([v > 0 for v in pos.values()]):.0f} | "
                    f"{100 * np.mean([v > 0 for v in neg_all]):.0f}")
        else:
            cell = "– | – | –"
        return f"| {name} | {cell} | " + " | ".join(f"{100 * np.mean(sp[a]):.0f}" if sp[a] else "–" for a in ARMS) + " |"

    dur = [c["e1"] - c["e0"] + 1 for c in clips]
    L = ["# A running \"addressed to me\" score from the frozen layer-16 probe, and when Moshi speaks", "",
         f"Test set, {len(clips)} clips ({', '.join(ARMS)}); event line {min(dur)}–{max(dur)} frames of 80 ms, median {int(np.median(dur))}. "
         "Score at a moment = the frozen sentence-mean probe applied to the causal mean of the layer-16 states from the line's first "
         "frame to that moment. AUC: interruption against both side-talk lines, 95% bootstrap over scripts. \"Above 0\": share of "
         "lines the probe would call addressed to the assistant. \"Speaking\": a word token of Moshi's in the last 0.4 s.", "",
         "| moment | AUC | interruptions above 0, % | side-talk above 0, % | Moshi speaking: int, % | st_unrelated, % | st_related, % |",
         "|---|---|---|---|---|---|---|"]
    L.append(row("1 s before the line", lambda c: at(c, c["e0"] - 12)))
    L.append(row("line starts", lambda c: at(c, c["e0"])))
    for q in (0.25, 0.5, 0.75):
        L.append(row(f"{int(100 * q)}% of the line heard", lambda c, q=q: at(c, c["e0"] + int(round(q * (c["e1"] - c["e0"]))))))
    for k in (-12, -9, -6, -3, 0, 3, 6, 12):
        name = "line ends" if k == 0 else f"{abs(k) * 0.08:.2f} s {'before' if k < 0 else 'after'} the end"
        L.append(row(name, lambda c, k=k: at(c, c["e1"] + k) if c["e1"] + k >= c["e0"] - 12 else None))
    # onset: first new word token after the line's start, relative to the line's end
    L += ["", "## When Moshi's next word comes", "",
          "First frame with a word token after a pause of at least 0.4 s without one, searched from the line's start: a new stretch "
          "of speech. Counted relative to the line's end.", "",
          "| arm | clips | never stopped for 0.4 s during the line, % | new stretch starts before the line ends, % | within 0.5 s after the end, % | later or none in the dump, % |",
          "|---|---|---|---|---|---|"]
    for arm in ARMS:
        cs = [c for c in clips if c["arm"] == arm]
        never = before = soon = late = 0
        for c in cs:
            fr, word = c["fr"], c["word"]
            idx = [i for i in range(len(fr)) if c["e0"] <= fr[i] <= c["e1"]]
            paused = [i for i in idx if not word[max(0, i - 4): i + 1].any()]
            if not paused:
                never += 1
                continue
            nxt = [i for i in range(paused[0], len(fr)) if word[i]]
            if not nxt:
                late += 1
            elif fr[nxt[0]] <= c["e1"]:
                before += 1
            elif fr[nxt[0]] <= c["e1"] + 6:
                soon += 1
            else:
                late += 1
        n = len(cs)
        L.append(f"| {arm} | {n} | {100 * never / n:.0f} | {100 * before / n:.0f} | {100 * soon / n:.0f} | {100 * late / n:.0f} |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.md:
        Path(args.md).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
