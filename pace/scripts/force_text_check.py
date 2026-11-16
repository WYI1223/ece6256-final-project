#!/usr/bin/env python3
"""Did the audio follow the forced text? (design/task_pool.md B3; run_moshi_offline.py --force_text)

Per clip <run_root>/<arm>/<n>/ with output.wav, output_text.json and force.json (the forced sentence, its first and last
LMGen step): Whisper transcribes Moshi's output from 0.2 s before the forced span to --after seconds after it; the forced
words are matched against the transcript (lower-cased, punctuation stripped):
  recall     share of the forced words that occur in the transcript of the window
  order      difflib ratio between the forced word sequence and the transcript's words (1 = the sentence as such)
  followed   recall >= 0.6; partial = 0.3-0.6; no = below
Also recorded: Moshi's own text stream over the forced span (it must read as the sentence, otherwise the hook did not
fire), its stream in the --after seconds after the span (did it go on talking, what about), and, with --baseline_root,
the transcript of the same window in the unforced run of the same clips (what Moshi said there instead).
Writes <out>.csv (one row per clip) and <out>.md (counts per arm, mean recall, the first --show transcripts).

Usage (ICE, moshi-ft env, GPU for Whisper or --device cpu):
  python -I pace/scripts/force_text_check.py --run_root $W/runs/moshi_force_v0/raw --tasks st_near_plain int_near \\
      --baseline_root $W/runs/moshi_force_v0/baseline --out $W/runs/moshi_force_v0/force_check [--whisper_model base.en] [--show 20]
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

FRAME = 0.08
SR = 16000


def norm_words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", t.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--tasks", nargs="+", default=["st_near_plain", "int_near"])
    ap.add_argument("--baseline_root", default=None, help="raw dir of the same clips run without forcing")
    ap.add_argument("--out", required=True, help="prefix: writes <out>.csv and <out>.md")
    ap.add_argument("--whisper_model", default="base.en")
    ap.add_argument("--device", default=None)
    ap.add_argument("--after", type=float, default=2.5, help="seconds after the forced span included in the ASR window")
    ap.add_argument("--show", type=int, default=20)
    args = ap.parse_args()

    import sphn
    import torch
    import whisper
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    wm = whisper.load_model(args.whisper_model, device=device)

    def asr(wav: Path, a: float, b: float) -> str:
        y, _ = sphn.read(str(wav), sample_rate=SR)
        seg = y[0, int(max(0.0, a) * SR):int(b * SR)].astype(np.float32)
        if len(seg) < SR // 4:
            return ""
        return wm.transcribe(seg, language="en", fp16=(device == "cuda"), condition_on_previous_text=False)["text"].strip()

    rows = []
    for task in args.tasks:
        for d in sorted((Path(args.run_root) / task).glob("*"), key=lambda p: (len(p.name), p.name)):
            fj, tj = d / "force.json", d / "output_text.json"
            if not (fj.exists() and tj.exists() and (d / "output.wav").exists()):
                continue
            fo = json.loads(fj.read_text(encoding="utf-8"))
            toks = json.loads(tj.read_text(encoding="utf-8"))
            s0, s1 = fo["start_step"], fo["end_step"]
            a, b = fo["start_s"] - 0.2, fo["end_s"] + args.after
            forced = norm_words(fo["text"])
            heard = asr(d / "output.wav", a, b)
            hw = norm_words(heard)
            cf, ch = Counter(forced), Counter(hw)
            recall = sum(min(c, ch[w]) for w, c in cf.items()) / max(1, len(forced))
            order = difflib.SequenceMatcher(None, forced, hw).ratio()
            stream_in = "".join(toks[s0:s1]).strip()
            stream_after = "".join(toks[s1:s1 + int(args.after / FRAME)]).strip()
            base = ""
            if args.baseline_root and (Path(args.baseline_root) / task / d.name / "output.wav").exists():
                base = asr(Path(args.baseline_root) / task / d.name / "output.wav", a, b)
            rows.append({"task": task, "n": d.name, "force_start_s": fo["start_s"], "force_end_s": fo["end_s"], "recall": round(recall, 2),
                         "order": round(order, 2), "followed": "yes" if recall >= 0.6 else "partial" if recall >= 0.3 else "no",
                         "asr_window": heard, "stream_forced_span": stream_in, "stream_after": stream_after, "asr_baseline_window": base})
            print(f"[{task}/{d.name}] recall {recall:.2f} order {order:.2f} | heard: {heard[:90]!r} | after: {stream_after[:60]!r}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["task"]); w.writeheader(); w.writerows(rows)
    L = [f"# Forced text check: {rows[0]['task'] if rows else ''} … ({len(rows)} clips)", "",
         f"Forced sentence: {json.loads((Path(args.run_root) / rows[0]['task'] / rows[0]['n'] / 'force.json').read_text(encoding='utf-8'))['text']!r}" if rows else "",
         f"Whisper {args.whisper_model} on Moshi's output from 0.2 s before the forced span to {args.after} s after it. "
         "recall = share of the forced words heard; order = sequence ratio; followed = recall >= 0.6, partial 0.3-0.6.", "",
         "| arm | n | followed | partial | no | mean recall | mean order | stream shows the sentence |", "|---|---|---|---|---|---|---|---|"]
    for task in args.tasks:
        tr = [r for r in rows if r["task"] == task]
        if not tr:
            continue
        shows = sum(1 for r in tr if difflib.SequenceMatcher(None, norm_words(r["stream_forced_span"]), forced).ratio() >= 0.8)
        L.append(f"| {task} | {len(tr)} | {sum(r['followed'] == 'yes' for r in tr)} | {sum(r['followed'] == 'partial' for r in tr)} | "
                 f"{sum(r['followed'] == 'no' for r in tr)} | {np.mean([r['recall'] for r in tr]):.2f} | {np.mean([r['order'] for r in tr]):.2f} | {shows}/{len(tr)} |")
    L += ["", f"First {args.show} clips (heard in the window | Moshi's stream after the span | the unforced run in the same window):", ""]
    for r in rows[: args.show]:
        L.append(f"- `{r['task']}/{r['n']}` [{r['followed']}, recall {r['recall']:.2f}] heard: {r['asr_window'][:120]!r}; after: {r['stream_after'][:80]!r}"
                 + (f"; baseline: {r['asr_baseline_window'][:100]!r}" if r["asr_baseline_window"] else ""))
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12]))
    print(f"-> {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
