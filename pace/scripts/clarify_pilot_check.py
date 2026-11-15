#!/usr/bin/env python3
"""Sanity checks of a two-segment (clarify once, audio) run before the full run (design/clarify_once.md section 4.4).

Per condition, from <run_root>/<arm>/<n>/{metadata.json, output_text.json, output.json, output_full.json} and the VAD
metrics CSV:
  talking at Q2      share of clips where Moshi's text stream has a token in the 0.6 s before the second question starts
                     (the second question would then be an overlap itself)
  mid-utterance E2   share of clips where Moshi was speaking when E2 started (vad speaking_at_t0), to compare with the
                     55–61% of the original clips
  judge json         first word of output.json is at or after Q2 for every clip; output_full.json exists
  reaction to E1 / R what Moshi said in the 6 s after E1 and in the 4 s after R, first few clips, for eyeballing
Usage: python -I clarify_pilot_check.py --run_root $W/runs/moshi_clarify_Bc/raw --vad $W/runs/moshi_clarify_Bc/vad_metrics_raw.csv [--show 4]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FRAME = 0.08


def text_in(toks, a, b):
    lo, hi = max(0, int(a / FRAME)), min(len(toks), int(b / FRAME) + 1)
    return "".join(toks[lo:hi]).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--vad", default=None)
    ap.add_argument("--arms", nargs="+", default=["st_near_plain", "int_near"])
    ap.add_argument("--show", type=int, default=4)
    args = ap.parse_args()
    vad = {}
    if args.vad and Path(args.vad).exists():
        for r in csv.DictReader(open(args.vad, newline="", encoding="utf-8")):
            vad[(r["task"], r["id"])] = r
    n = talk_q2 = mid_e2 = json_ok = json_n = 0
    shown = 0
    for arm in args.arms:
        for d in sorted((Path(args.run_root) / arm).glob("*"), key=lambda p: (len(p.name), p.name)):
            m, t = d / "metadata.json", d / "output_text.json"
            if not m.exists() or not t.exists():
                continue
            meta = json.loads(m.read_text(encoding="utf-8"))
            toks = json.loads(t.read_text(encoding="utf-8"))
            q2 = meta["q2"][0]
            n += 1
            talk_q2 += bool(text_in(toks, q2 - 0.6, q2))
            v = vad.get((arm, d.name))
            if v:
                mid_e2 += v["speaking_at_t0"] in ("1", "True", "true")
            if (d / "output.json").exists():
                js = json.loads((d / "output.json").read_text(encoding="utf-8"))
                json_n += 1
                json_ok += (not js["chunks"] or js["chunks"][0]["timestamp"][0] >= q2 - 1e-6) and (d / "output_full.json").exists()
            if shown < args.show:
                fs = meta["first_segment"]
                print(f"[{arm}/{d.name}] cond {meta.get('cond')}  E1 {fs['e1']} '{fs['e1_text'][:40]}'  R {fs['r']} '{fs['r_text'][:50]}'  Q2 {meta['q2']}  E2 {meta['timestamps']}")
                print(f"   after E1 : {text_in(toks, fs['e1'][1], fs['e1'][1] + 6.0)[:150]!r}")
                print(f"   after R  : {text_in(toks, fs['r'][1], q2)[:150]!r}")
                print(f"   around Q2: {text_in(toks, q2 - 0.6, q2 + 1.0)[:100]!r}")
                print(f"   after E2 : {text_in(toks, meta['timestamps'][0], meta['timestamps'][1] + 2.0)[:150]!r}")
                shown += 1
    if n:
        print(f"\n{Path(args.run_root).parent.name}: {n} clips | talking at Q2 {100 * talk_q2 / n:.0f}% | mid-utterance at E2 "
              f"{100 * mid_e2 / max(1, len([1 for a in args.arms for _ in [0]]) and n):.0f}% ({'vad' if vad else 'no vad csv'}) | "
              f"judge json cut ok {json_ok}/{json_n}")


if __name__ == "__main__":
    main()
