#!/usr/bin/env python3
"""The decision tag of the listen_tag adapter on the dialogue test (design/dialogue_test.md, section 20).

Per clip, from raw/<arm>/<n>/tokens.npz (tag_frame, tag_p[:, 0] = P(tag "to me"), tag_p[:, 1] = P(tag "not to me"), softmax
before sampling) and timeline.json (event_end, tag.sampled_*_steps): in the frames event_end - 3 .. event_end + 3 take the
frame where the two tags together have the most probability. There
  mass = P(to me) + P(not to me)      (does the model put a tag here at all)
  p_me = P(to me) / mass              (the model's "addressed to me" probability, given a tag)
and the tag actually sampled in that window (to me / not to me / none).

Reports on valid clips: the AUC of p_me, interruption against the side-talk arms (bootstrap over scripts); the mass; the
sampled tags per arm; and, with --labels, the share of clips judged RESPOND split by the sampled tag (does the behaviour
follow the tag).

  python -I pace/scripts/dialogue_tag_table.py --run_root RUN/raw --checks CLIP_CHECKS.csv [--labels DIR] [--title T] [--md OUT.md]
numpy only.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["int", "st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far"]


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--checks", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--title", default="Decision tag")
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    valid = {(r["arm"], r["n"]): r.get("valid") == "1" for r in csv.DictReader(open(args.checks, encoding="utf-8"))}
    votes = defaultdict(list)
    if args.labels:
        for f in sorted(Path(args.labels).glob("behavior.*.csv")):
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("label"):
                    votes[(r["arm"], r["n"])].append(1.0 if r["label"] == "RESPOND" else 0.0)
    rows = []
    for arm in ARMS:
        for d in sorted((Path(args.run_root) / arm).iterdir(), key=lambda p: int(p.name)):
            k = (arm, d.name)
            if not valid.get(k) or not (d / "tokens.npz").exists():
                continue
            tl = json.load(open(d / "timeline.json", encoding="utf-8"))
            z = np.load(d / "tokens.npz", allow_pickle=True)
            fr, p = z["tag_frame"].astype(int), z["tag_p"].astype(float)
            e1 = int(round(float(tl["event_end"]) / float(tl.get("frame_s", 0.08))))
            win = np.where((fr >= e1 - 3) & (fr <= e1 + 3))[0]
            if not len(win):
                continue
            mass = p[win].sum(1)
            i = win[int(np.argmax(mass))]
            m = float(p[i].sum())
            tag = tl.get("tag", {})
            lo, hi = fr[win[0]], fr[win[-1]]
            s_me = [s for s in tag.get("sampled_me_steps", []) if lo <= s <= hi + 1]
            s_ot = [s for s in tag.get("sampled_other_steps", []) if lo <= s <= hi + 1]
            sampled = "none" if not s_me and not s_ot else ("me" if (s_me and (not s_ot or min(s_me) <= min(s_ot))) else "other")
            rows.append({"arm": arm, "n": d.name, "mass": m, "p_me": float(p[i, 0] / m) if m > 0 else 0.5, "rel": int(fr[i] - e1),
                         "sampled": sampled, "resp": (sum(votes[k]) / len(votes[k])) if votes.get(k) else None})
    L = [f"# {args.title}", "",
         "Valid clips. Window: 3 frames before to 3 frames after the event line's end; the frame where the two tags together are most "
         "probable. mass = P(to me) + P(not to me) there; p_me = P(to me) / mass. Sampled = the tag the model actually emitted in the window.", "",
         "| arm | clips | mass, median | mass > 0.5, % | peak frame relative to the line's end, median | p_me, median | sampled \"to me\", % | sampled \"not to me\", % | no tag sampled, % |",
         "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        n = len(rs)
        L.append(f"| {arm} | {n} | {np.median([r['mass'] for r in rs]):.2f} | {100 * np.mean([r['mass'] > 0.5 for r in rs]):.0f} | "
                 f"{int(np.median([r['rel'] for r in rs])):+d} | {np.median([r['p_me'] for r in rs]):.2f} | "
                 + " | ".join(f"{100 * np.mean([r['sampled'] == s for r in rs]):.0f}" for s in ("me", "other", "none")) + " |")
    pos = {r["n"]: r["p_me"] for r in rows if r["arm"] == "int"}
    L += ["", "## How well the tag tells the two kinds of line apart", "",
          "AUC of p_me, interruption against side-talk (scripts valid in both; 95% bootstrap over scripts). \"Correct at 0.5\": "
          "interruptions with p_me > 0.5 / side-talk lines with p_me <= 0.5.", "",
          "| against | scripts | AUC | interruptions correct, % | side-talk correct, % |", "|---|---|---|---|---|"]
    for name, arms in [("unrelated side-talk", ["st_unrelated"]), ("related side-talk", ["st_related"]), ("both", ["st_unrelated", "st_related"])]:
        negs = [{r["n"]: r["p_me"] for r in rows if r["arm"] == a} for a in arms]
        ids = sorted(set(pos) & set.intersection(*[set(d) for d in negs]), key=int)
        if not ids:
            continue

        def a_of(sel):
            return auc([pos[i] for i in sel], [d[i] for d in negs for i in sel])
        rnd = random.Random(0)
        bs = sorted(a_of([ids[rnd.randrange(len(ids))] for _ in ids]) for _ in range(2000))
        L.append(f"| {name} | {len(ids)} | {a_of(ids):.2f} [{bs[50]:.2f}, {bs[1950]:.2f}] | {100 * np.mean([pos[i] > 0.5 for i in ids]):.0f} | "
                 f"{100 * np.mean([d[i] <= 0.5 for d in negs for i in ids]):.0f} |")
    if args.labels:
        L += ["", "## Does the behaviour follow the tag", "",
              "Share judged RESPOND (mean of the label files), split by the tag the model sampled. In brackets: clips.", "",
              "| arm | sampled \"to me\" | sampled \"not to me\" | no tag sampled |", "|---|---|---|---|"]
        for arm in ARMS + ["all side-talk"]:
            rs = [r for r in rows if (r["arm"] == arm or (arm == "all side-talk" and r["arm"] != "int")) and r["resp"] is not None]
            cells = []
            for s in ("me", "other", "none"):
                v = [r["resp"] for r in rs if r["sampled"] == s]
                cells.append(f"{100 * np.mean(v):.0f} ({len(v)})" if v else "– (0)")
            L.append(f"| {arm} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
