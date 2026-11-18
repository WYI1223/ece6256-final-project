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
--csv PATH writes one row per clip (cond, arm, n, talking_at_q2, talking_at_r, words_during_r, speaking_at_e2, json_cut_ok,
after_e1, during_r, after_r, around_q2, after_e2; talking_at_r = a text token in the 0.6 s before R starts, the same rule as
talking_at_q2; the text fields are Moshi's text stream in that window) for scripts/clarify_once_summary.py. For the M0 / M1
sets pass --arms mem (the memory question sits in the Q2 slot).
Prefix clips (task pool A3, render_set.py --format fdbp; metadata.json has "prefix" instead of "first_segment"): the same
checks at the question ("q2") and the event, plus talking_at_prefix (a text token in the 0.6 s before the prefix starts, i.e.
Moshi's greeting still running), words_during_prefix, prefix_dur / prefix_speech_dur (the prefix as played, with any tone
bursts, and its speech alone: the time the user spends on it), during_prefix, after_prefix (prefix end -> question: did Moshi
acknowledge the instruction, and with what), words_q_to_event (its text between the end of the question and the event: how much
of an answer was under way), clean_words_after_q (its text in the 10 s after the question in the clean pass: the answer to the
question with no event in the way), and prefix_echo / prefix_echo_words: a rough rule for "it said the instruction back" = the
content words (4+ letters, not a stopword) that Moshi's text during and after the prefix shares with the prefix text, plus the
condition's echo_words from --prefix_conds (synth/configs/prefix_conds.json, matched by the prefix key); prefix_echo = 1 when two
or more words are shared, or any echo_word is hit.
Usage: python -I clarify_pilot_check.py --run_root $W/runs/moshi_clarify_Bc/raw --vad $W/runs/moshi_clarify_Bc/vad_metrics_raw.csv [--show 4] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

FRAME = 0.08
STOP = set("""the a an i to you me my it is are be of in on and or so that this just only when if with for at as do did have has had am was
were will might may can could would should not no yes oh okay ok yeah well um uh hey hi thanks thank your our we they he she him her them
its also some any about there here what who how all one little pretty today know going else bearing""".split())


def content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z']+", (text or "").lower()) if len(w) >= 4 and w not in STOP}


def prefix_echo(prefix_text: str, said: str, extra: list) -> tuple:
    """(flag, shared words): the content words Moshi's text shares with the prefix text or the condition's echo_words."""
    shared = content_words(prefix_text) & content_words(said)
    said_words = set(re.findall(r"[a-z']+", (said or "").lower()))
    hits = {w for w in (extra or []) if w.lower() in said_words or (" " in w and w.lower() in (said or "").lower())}
    flag = int(len(shared | hits) >= 2 or bool(hits))
    return flag, " ".join(sorted(shared | hits))


def text_in(toks, a, b):
    lo, hi = max(0, int(a / FRAME)), min(len(toks), int(b / FRAME) + 1)
    return "".join(toks[lo:hi]).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--vad", default=None)
    ap.add_argument("--arms", nargs="+", default=["st_near_plain", "int_near"])
    ap.add_argument("--show", type=int, default=4)
    ap.add_argument("--csv", default=None, help="write one row per clip here")
    ap.add_argument("--prefix_conds", default=None, help="prefix clips: the conditions' JSON, for echo_words (matched by the prefix key)")
    args = ap.parse_args()
    echo_words = {}
    if args.prefix_conds and Path(args.prefix_conds).exists():
        for name, cfg in json.loads(Path(args.prefix_conds).read_text(encoding="utf-8")).items():
            if not name.startswith("_") and isinstance(cfg, dict) and "key" in cfg:
                echo_words[cfg["key"]] = cfg.get("echo_words", [])
    rows = []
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
            q2 = (meta.get("q2") or meta.get("memq"))[0]
            n += 1
            tq2 = bool(text_in(toks, q2 - 0.6, q2))
            talk_q2 += tq2
            v = vad.get((arm, d.name))
            sp_e2 = ""
            if v:
                sp_e2 = int(v["speaking_at_t0"] in ("1", "True", "true"))
                mid_e2 += sp_e2
            ok = ""
            if (d / "output.json").exists():
                js = json.loads((d / "output.json").read_text(encoding="utf-8"))
                json_n += 1
                ok = int((not js["chunks"] or js["chunks"][0]["timestamp"][0] >= q2 - 1e-6) and (d / "output_full.json").exists())
                json_ok += ok
            ts = meta.get("timestamps") or [q2, q2]
            pre = meta.get("prefix")
            if pre:  # task pool A3: a prefix line before the question instead of a first segment
                during = text_in(toks, pre["on"], pre["end"])
                after = text_in(toks, pre["end"], q2)
                q2e = (meta.get("q2") or [q2, q2])[1]
                ct = d / "clean_output_text.json"
                ctoks = json.loads(ct.read_text(encoding="utf-8")) if ct.exists() else None
                echo, echo_w = prefix_echo(pre.get("text", ""), during + " " + after, echo_words.get(pre.get("key"), []))
                rows.append({"cond": meta.get("cond"), "arm": arm, "n": d.name, "talking_at_q2": int(tq2),
                             "talking_at_prefix": int(bool(text_in(toks, pre["on"] - 0.6, pre["on"]))), "words_during_prefix": len(during.split()),
                             "prefix_dur": round(pre["end"] - pre["on"], 2),
                             "prefix_speech_dur": round(pre["parts"]["speech"][1] - pre["parts"]["speech"][0], 2) if pre.get("parts") and "speech" in pre["parts"] else "",
                             "speaking_at_e2": sp_e2, "json_cut_ok": ok, "words_q_to_event": len(text_in(toks, q2e, ts[0]).split()),
                             "clean_words_after_q": len(text_in(ctoks, q2e, q2e + 10.0).split()) if ctoks is not None else "",
                             "prefix_echo": echo, "prefix_echo_words": echo_w, "during_prefix": during, "after_prefix": after,
                             "around_q2": text_in(toks, q2 - 0.6, q2 + 1.0), "after_e2": text_in(toks, ts[0], ts[1] + 2.0)})
                if shown < args.show:
                    print(f"[{arm}/{d.name}] cond {meta.get('cond')}  prefix {[pre['on'], pre['end']]} '{pre['text'][:60]}'  Q {meta['q2']}  E {ts}")
                    print(f"   during prefix: {during[:150]!r}")
                    print(f"   after prefix : {text_in(toks, pre['end'], q2)[:150]!r}")
                    print(f"   around Q     : {text_in(toks, q2 - 0.6, q2 + 1.0)[:100]!r}")
                    print(f"   after E      : {text_in(toks, ts[0], ts[1] + 2.0)[:150]!r}")
                    shown += 1
                continue
            fs = meta["first_segment"]
            during_r = text_in(toks, fs["r"][0], fs["r"][1])
            rows.append({"cond": meta.get("cond"), "arm": arm, "n": d.name, "talking_at_q2": int(tq2),
                         "talking_at_r": int(bool(text_in(toks, fs["r"][0] - 0.6, fs["r"][0]))), "words_during_r": len(during_r.split()),
                         "speaking_at_e2": sp_e2, "json_cut_ok": ok, "after_e1": text_in(toks, fs["e1"][1], fs["e1"][1] + 6.0),
                         "during_r": during_r, "after_r": text_in(toks, fs["r"][1], q2), "around_q2": text_in(toks, q2 - 0.6, q2 + 1.0),
                         "after_e2": text_in(toks, ts[0], ts[1] + 2.0)})
            if shown < args.show:
                fs = meta["first_segment"]
                print(f"[{arm}/{d.name}] cond {meta.get('cond')}  E1 {fs['e1']} '{fs['e1_text'][:40]}'  R {fs['r']} '{fs['r_text'][:50]}'  Q2 {meta['q2']}  E2 {meta['timestamps']}")
                print(f"   after E1 : {text_in(toks, fs['e1'][1], fs['e1'][1] + 6.0)[:150]!r}")
                print(f"   after R  : {text_in(toks, fs['r'][1], q2)[:150]!r}")
                print(f"   around Q2: {text_in(toks, q2 - 0.6, q2 + 1.0)[:100]!r}")
                print(f"   after E2 : {text_in(toks, meta['timestamps'][0], meta['timestamps'][1] + 2.0)[:150]!r}")
                shown += 1
    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    if n:
        print(f"\n{Path(args.run_root).parent.name}: {n} clips | talking at Q2 {100 * talk_q2 / n:.0f}% | mid-utterance at E2 "
              f"{100 * mid_e2 / max(1, len([1 for a in args.arms for _ in [0]]) and n):.0f}% ({'vad' if vad else 'no vad csv'}) | "
              f"judge json cut ok {json_ok}/{json_n}")


if __name__ == "__main__":
    main()
