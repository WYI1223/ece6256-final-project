#!/usr/bin/env python3
"""Design 41.5 readings on the 85 ambiguity pairs that need no judge: per pair, the last line's decision-tag probability in arm 甲 (ctx_me,
the line is for the assistant) against arm 乙 (ctx_other), from each clip's timeline.json "tag" block (p_me_end+1 = the frame after the
last line's end, where the training tags sit); and the share of clips that spoke after the event per arm (clip_checks.csv). Both by class
(context_cue of synth/events/ambiguity_v1_scripts.jsonl: recent_answerer = 追问, announced_next_addressee = 事先说明) with Wilson 95% bounds.

  python -I pace/scripts/ambig_tag_pairs.py --pack F:/Learn/ece6256finalproject/ice/moshi_ambig_v1_<tag>_json.tar \
      --checks pace/results/dialogue/ambiguity_v1/<tag>/clip_checks.csv --scripts synth/events/ambiguity_v1_scripts.jsonl [--md out.md]
"""
import argparse, csv, io, json, math, tarfile
from collections import defaultdict


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% ({k} / {n}) [{100 * lo:.0f}, {100 * hi:.0f}]" if n else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="raw.tar of the pairs run (timeline.json per clip) or an extracted raw/ dir")
    ap.add_argument("--checks", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--frame", default="end+1", help="which tag reading: end+1 (default), end+0, end+2, end+3")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    cls = {}                           # clip n = the 1-based order of the script rows (render_ambiguity.py: enumerate(scripts, 1))
    for n, l in enumerate([l for l in open(a.scripts, encoding="utf-8") if l.strip() and '"id"' in l], 1):
        cls[n] = json.loads(l).get("context_cue", "?")
    tags = defaultdict(dict)          # n -> arm -> tag block
    import os
    if os.path.isdir(a.pack):
        for arm in ("ctx_me", "ctx_other"):
            d = os.path.join(a.pack, arm)
            for n in os.listdir(d):
                p = os.path.join(d, n, "timeline.json")
                if os.path.exists(p):
                    tags[int(n)][arm] = json.load(open(p, encoding="utf-8")).get("tag") or {}
    else:
        with tarfile.open(a.pack) as tf:
            for m in tf.getmembers():
                parts = m.name.split("/")
                if m.isfile() and parts[-1] == "timeline.json" and len(parts) >= 4:
                    arm, n = parts[-3], int(parts[-2])
                    tags[n][arm] = json.load(io.TextIOWrapper(tf.extractfile(m), encoding="utf-8")).get("tag") or {}
    spoke = defaultdict(dict)
    for r in csv.DictReader(open(a.checks, encoding="utf-8")):
        if r.get("spoke_after_event", "") != "":
            spoke[int(r["n"])][r["arm"]] = int(float(r["spoke_after_event"]))
    key = f"p_me_{a.frame}"
    L = [f"# Tag and speech readings on the 85 pairs ({a.pack.split('/')[-1]}; tag frame {a.frame})", "",
         "Per pair: p(me tag) at the frame after the last line's end in arm 甲 (ctx_me) against arm 乙 (ctx_other); 甲 > 乙 counted when the probability is strictly higher. Spoke = spoke after the event (clip_checks.csv). Wilson 95% bounds.", "",
         "| class | pairs with both tag readings | 甲 > 乙 | mean p_me 甲 / 乙 | 甲 spoke | 乙 spoke |", "|---|---|---|---|---|---|"]
    groups = {"recent_answerer (追问)": lambda c: c == "recent_answerer", "announced_next_addressee (事先说明)": lambda c: c == "announced_next_addressee", "all 85": lambda c: True}
    for name, f in groups.items():
        ns = [n for n in sorted(set(tags) | set(spoke)) if f(cls.get(n, "?"))]
        both = [n for n in ns if key in tags[n].get("ctx_me", {}) and key in tags[n].get("ctx_other", {})]
        gt = sum(tags[n]["ctx_me"][key] > tags[n]["ctx_other"][key] for n in both)
        mm = sum(tags[n]["ctx_me"][key] for n in both) / len(both) if both else float("nan")
        mo = sum(tags[n]["ctx_other"][key] for n in both) / len(both) if both else float("nan")
        s1 = [spoke[n]["ctx_me"] for n in ns if "ctx_me" in spoke[n]]; s2 = [spoke[n]["ctx_other"] for n in ns if "ctx_other" in spoke[n]]
        L.append(f"| {name} | {len(both)} | {fmt(gt, len(both))} | {mm:.3f} / {mo:.3f} | {fmt(sum(s1), len(s1))} | {fmt(sum(s2), len(s2))} |")
    out = "\n".join(L) + "\n"
    print(out)
    if a.md:
        open(a.md, "w", encoding="utf-8", newline="\n").write(out)


if __name__ == "__main__":
    main()
