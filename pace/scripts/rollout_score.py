#!/usr/bin/env python3
"""Raw quantities of every rollout of pace/scripts/rollout_sample.py, one csv row per rollout (design/dialogue_test.md section 30).
No reward is computed here: the design text combines the columns; pace/scripts/rollout_pairs.py takes the rule as an argument.

Columns (times in seconds, frames of 80 ms; "ref" = the event's end for int / st samples, the question's end for no-event samples):
  id, cls, k, cut_frame, cut_s, ref_s
  words_window        words whose start lies in the preference window [cut, cut + --window frames)
  words_free          words in the whole free stretch
  first_word_rel_ref  start of the first sampled word minus ref ("" when none)
  first_word_rel_cut  the same relative to the cut
  tag_token, tag_label, tag_p_me, tag_p_other   int / st: the text token sampled at the sample's tag frame (me / other / none) and the
                      probabilities of the two tag tokens before sampling at that frame (TagReader); "" for no-event samples
  new_stretch_status  pace/scripts/dialogue_checks.new_stretch over the sample's words before the cut + the sampled words, with
                      ev0 / ev1 = the event's start / end (int / st) or the question's end twice (no-event): new | no_pause | silent
  new_stretch_rel_end the start of the new stretch minus ev1 (status new only)
  speech_free_s       seconds of the free audio above --speech_db dBFS (per 80 ms frame)
  speech_window_s     the same inside the preference window
  pcm_dbfs_median     median frame level of the free audio
  text                the sampled words

Group summary (--summary): per class and per column, the share of samples whose K rollouts are not all equal; the share where
*every* listed column is equal across the K rollouts is the "no learning signal" share the design reads.

  python -I pace/scripts/rollout_score.py --roots $W/runs/rollout_v0/int $W/runs/rollout_v0/st $W/runs/rollout_v0/noans \\
      --out $W/runs/rollout_v0/scores.csv --summary $W/runs/rollout_v0/summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "synth" / "scripts"))
from dialogue_checks import new_stretch  # noqa: E402
from build_listen_targets import FPS, FRAME  # noqa: E402

COLS = ["id", "cls", "k", "cut_frame", "cut_s", "ref_s", "words_window", "words_free", "first_word_rel_ref", "first_word_rel_cut",
        "tag_token", "tag_label", "tag_p_me", "tag_p_other", "new_stretch_status", "new_stretch_rel_end", "speech_free_s", "speech_window_s",
        "pcm_dbfs_median", "forced_missing", "text"]
SIGNAL_COLS = ["words_window", "first_word_rel_ref", "tag_label", "new_stretch_status", "speech_window_s"]


def frame_db(y: np.ndarray) -> np.ndarray:
    n = len(y) // FRAME
    if n == 0:
        return np.zeros(0, np.float32)
    f = y[: n * FRAME].astype(np.float32).reshape(n, FRAME)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1) + 1e-12))


def score(meta: dict, z, sample_words: list, window: int, speech_db: float, tag_ids: list) -> dict:
    cls, cut = meta["cls"], int(meta["cut_frame"])
    cut_s = cut / FPS
    if cls in ("int", "st"):
        ev0, ev1 = float(meta["event"]["start"]), float(meta["event"]["end"])
        ref = ev1
    else:
        ref = float(meta["question_end_s"])
        ev0 = ev1 = ref
    words = meta["words"]
    win_end = (cut + window) / FPS
    starts = [float(w[1][0]) for w in words]
    toks = np.asarray(z["text_tokens"]).tolist()
    tag_p = np.asarray(z["tag_p"], np.float32)
    r = {"id": meta["id"], "cls": cls, "k": meta["k"], "cut_frame": cut, "cut_s": round(cut_s, 2), "ref_s": round(ref, 2),
         "words_window": sum(1 for s in starts if cut_s - 1e-6 <= s < win_end), "words_free": len(words),
         "first_word_rel_ref": round(min(starts) - ref, 2) if starts else "", "first_word_rel_cut": round(min(starts) - cut_s, 2) if starts else "",
         "tag_token": "", "tag_label": "", "tag_p_me": "", "tag_p_other": "", "forced_missing": meta.get("forced_missing", "")}
    if cls in ("int", "st") and meta.get("tag_frame") is not None:
        i = int(meta["tag_frame"]) - cut                      # the tag frame's position among the free content frames (0 when cut = tag frame)
        if 0 <= i < len(toks):
            t = toks[i]
            r["tag_token"] = t
            r["tag_label"] = "me" if t == tag_ids[0] else "other" if t == tag_ids[1] else "none"
        if 0 <= i < len(tag_p):
            r["tag_p_me"], r["tag_p_other"] = round(float(tag_p[i, 0]), 4), round(float(tag_p[i, 1]), 4)
    before = [{"start": s, "end": e} for s, e, _ in sample_words if s < cut_s - 1e-6]
    allw = before + [{"start": float(w[1][0]), "end": float(w[1][1])} for w in words]
    st, val = new_stretch(allw, ev0, ev1)
    r["new_stretch_status"], r["new_stretch_rel_end"] = st, val
    db = frame_db(np.asarray(z["pcm"], np.float32))
    r["speech_free_s"] = round(float((db > speech_db).sum()) / FPS, 2)
    r["speech_window_s"] = round(float((db[:window] > speech_db).sum()) / FPS, 2)
    r["pcm_dbfs_median"] = round(float(np.median(db)), 1) if len(db) else ""
    r["text"] = meta.get("text", "")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True, help="rollout_sample.py output dirs (each holds <id>/k<j>.{npz,json})")
    ap.add_argument("--out", required=True, help="scores csv")
    ap.add_argument("--summary", default=None, help="markdown group summary")
    ap.add_argument("--window", type=int, default=25, help="preference window in frames from the cut")
    ap.add_argument("--speech_db", type=float, default=-45.0, help="a frame above this level counts as speech")
    ap.add_argument("--tag_ids", default="1019,850")
    args = ap.parse_args()
    tag_ids = [int(v) for v in args.tag_ids.split(",")]
    rows = []
    for root in args.roots:
        for d in sorted(Path(root).iterdir()):
            if not d.is_dir():
                continue
            sample_words = None
            for jp in sorted(d.glob("k*.json")):
                meta = json.loads(jp.read_text(encoding="utf-8"))
                if sample_words is None:
                    sj = json.loads(Path(meta["path"]).with_suffix(".json").read_text(encoding="utf-8"))
                    sample_words = sorted((float(a[1][0]), float(a[1][1]), a[0]) for a in sj["alignments"] if a[2] == "SPEAKER_MAIN")
                with np.load(jp.with_suffix(".npz")) as z:
                    rows.append(score(meta, z, sample_words, args.window, args.speech_db, tag_ids))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rollouts -> {args.out}")
    if args.summary:
        groups = defaultdict(list)
        for r in rows:
            groups[(r["cls"], r["id"])].append(r)
        L = ["# Rollout groups: within-group variation of the raw quantities (design section 30, step 0)", "",
             f"{len(rows)} rollouts in {len(groups)} groups (samples); a group \"varies\" on a column when its rollouts do not all share the value. "
             f"\"all equal\" = every column of {', '.join(SIGNAL_COLS)} is identical within the group: no learning signal from the rules on these quantities.", "",
             "| class | groups | K | " + " | ".join(f"varies: {c}" for c in SIGNAL_COLS) + " | all equal | median words_window | median speech_window_s |",
             "|---|---|---|" + "---|" * len(SIGNAL_COLS) + "---|---|---|"]
        for cls in ("int", "st", "noans"):
            gs = [g for (c, _), g in groups.items() if c == cls]
            if not gs:
                continue
            k = statistics.median(len(g) for g in gs)
            var = {c: sum(1 for g in gs if len({str(r[c]) for r in g}) > 1) / len(gs) for c in SIGNAL_COLS}
            alleq = sum(1 for g in gs if all(len({str(r[c]) for r in g}) == 1 for c in SIGNAL_COLS)) / len(gs)
            L.append(f"| {cls} | {len(gs)} | {k:.0f} | " + " | ".join(f"{var[c]:.2f}" for c in SIGNAL_COLS)
                     + f" | {alleq:.2f} | {statistics.median(r['words_window'] for g in gs for r in g):.0f} | {statistics.median(r['speech_window_s'] for g in gs for r in g):.2f} |")
        if any(r["cls"] in ("int", "st") for r in rows):
            L += ["", "Tag token sampled at the tag frame (int / st):", "", "| class | me | other | none |", "|---|---|---|---|"]
            for cls in ("int", "st"):
                rs = [r for r in rows if r["cls"] == cls]
                if rs:
                    L.append(f"| {cls} | " + " | ".join(f"{sum(1 for r in rs if r['tag_label'] == lab) / len(rs):.2f}" for lab in ("me", "other", "none")) + " |")
        Path(args.summary).write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))


if __name__ == "__main__":
    main()
