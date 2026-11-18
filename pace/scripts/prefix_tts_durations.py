"""Rendered length of the prefix lines (task pool A3), from the TTS manifest.

Per manifest key: the condition it belongs to (from synth/configs/prefix_conds.json; earlier wordings are listed too), voice, words,
lines, median / mean / range of the rendered duration, words per second, the length as played (plus the tone bursts of a condition
with beeps), and the per-event paired difference against a reference condition (default I1) with an event bootstrap. The owner
asked for this difference to be reported as a reading, not only used as the job's stop rule: Chatterbox says the instruction
more slowly than a neutral line of the same word count, so a matched neutral line needs more words, and the seconds the user
spends on the instruction before the question (prefix + gap) are part of what the instruction costs.

  python -I pace/scripts/prefix_tts_durations.py --manifest $W/data/synth/tts_test_v0/manifest.jsonl \
      --prefix_conds synth/configs/prefix_conds.json [--ref I1] [--gap 3.0] [--keys lead_i1 lead_i0 lead_i1_v2 ...] \
      [--boot 2000] [--seed 0] [--out pace/results/prefix_audio/tts_durations.md]

Standard library only (runs on the ICE login node). Keys: by default every manifest key starting with "lead_i".
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path


def beep_seconds(b):
    """Length of one burst as render_set.py builds it: pad, n tones with gaps between, pad."""
    if not b:
        return 0.0
    n = int(b.get("n", 3))
    one = 2 * float(b.get("pad_ms", 300)) + n * float(b.get("tone_ms", 150)) + (n - 1) * float(b.get("gap_ms", 100))
    return one / 1000.0 * (int(bool(b.get("before", True))) + int(bool(b.get("after", True))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prefix_conds", required=True)
    ap.add_argument("--ref", default="I1", help="condition whose key is the reference of the paired differences")
    ap.add_argument("--gap", type=float, default=3.0, help="seconds between the prefix and the question in the set (GAP of the job)")
    ap.add_argument("--keys", nargs="*", default=None, help="manifest keys to report (default: every key starting with lead_i)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = {k: v for k, v in json.loads(Path(args.prefix_conds).read_text(encoding="utf-8")).items() if not k.startswith("_")}
    cond_of = {v["key"]: c for c, v in cfg.items()}
    rows = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    keys = args.keys or list(dict.fromkeys(r["key"] for r in rows if str(r["key"]).startswith("lead_i")))
    by_key = {k: [r for r in rows if r["key"] == k] for k in keys}
    ref_key = cfg[args.ref]["key"] if args.ref in cfg else None
    ref_dur = {r["event_id"]: r["dur"] for r in by_key.get(ref_key, [])}
    rng = random.Random(args.seed)

    L = ["# Rendered length of the prefix lines (A3)", "",
         f"Manifest `{args.manifest}`; conditions of `{args.prefix_conds}`; gap before the question {args.gap:.1f} s; paired differences "
         f"against {args.ref} (`{ref_key}`) over the events both keys have, {args.boot} event bootstraps (seed {args.seed}). "
         "\"Played\" adds the tone bursts of a condition with beeps to the rendered speech. Lines of a `ref` voice are one shared render.", "",
         "| condition | key | voice | words | lines | median s | mean s | range s | words / s | played + gap s | vs " + args.ref + " paired: median; mean [95% CI]; " + args.ref + " longer in |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        rs = by_key[k]
        if not rs:
            L.append(f"| – | `{k}` | – | – | 0 | – | – | – | – | – | – |")
            continue
        d = [float(r["dur"]) for r in rs]
        words = len(str(rs[0].get("text", "")).split())
        cond = cond_of.get(k, "(earlier wording)")
        voice = rs[0].get("voice", "same")
        med, mean = statistics.median(d), statistics.mean(d)
        beeps = beep_seconds(cfg[cond].get("beeps")) if cond in cfg else 0.0
        played = med + beeps + args.gap
        if ref_key and k != ref_key and ref_dur:
            pairs = [(ref_dur[r["event_id"]], float(r["dur"])) for r in rs if r["event_id"] in ref_dur]
            if len(pairs) >= 2:
                diffs = [a - b for a, b in pairs]
                boots = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(args.boot))
                lo, hi = boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, int(0.975 * len(boots)))]
                cmp = (f"{statistics.median(diffs):+.2f}; {statistics.mean(diffs):+.2f} [{lo:+.2f}, {hi:+.2f}]; "
                       f"{sum(x > 0 for x in diffs)} / {len(diffs)}")
            elif len(pairs) == 1:
                cmp = f"{pairs[0][0] - pairs[0][1]:+.2f} (one shared line against the {args.ref} median: {med - statistics.median(ref_dur.values()):+.2f})"
            else:
                cmp = f"{statistics.median(ref_dur.values()) - med:+.2f} (medians; no shared events)"
        elif k == ref_key:
            cmp = "reference"
        else:
            cmp = "–"
        L.append(f"| {cond} | `{k}` | {voice} | {words} | {len(d)} | {med:.1f} | {mean:.2f} | {min(d):.1f}–{max(d):.1f} | {words / med:.2f} | "
                 f"{played:.1f}" + (f" ({beeps:.1f} of beeps)" if beeps else "") + f" | {cmp} |")
    L += ["", "words / s = words of the line / median rendered length. A positive paired difference means the " + args.ref + " line is longer.", ""]
    text = "\n".join(L)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print("->", args.out)


if __name__ == "__main__":
    main()
