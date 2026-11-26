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


def first_sampled(tl: dict):
    """The first tag the model sampled after the last line's end and before its first word after it: 'me' / 'other' / 'next' / 'none'."""
    tg = tl.get("tag") or {}; fs = tl.get("frame_s") or 0.08; ee = tl.get("event_end")
    if ee is None:
        return None
    words = [w for w in (tl.get("model_words") or []) if (w["start"] if isinstance(w, dict) else w[1]) >= ee]
    limit = (words[0]["start"] if isinstance(words[0], dict) else words[0][1]) if words else float("inf")
    cands = []
    for name in ("me", "other", "next"):
        for s in tg.get(f"sampled_{name}_steps", []):
            if ee <= s * fs <= limit:
                cands.append((s, name))
    return min(cands)[1] if cands else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="raw.tar of the pairs run (timeline.json per clip) or an extracted raw/ dir")
    ap.add_argument("--checks", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--frame", default="end+1", help="which tag reading: end+1 (default), end+0, end+2, end+3")
    ap.add_argument("--mode", default="prob", choices=["prob", "sampled"], help="prob: p(me) at --frame; sampled (design 41.8): the first tag the model itself sampled between the last line's end and its first word after it (me / other / next / none); 甲 > 乙 = 甲 sampled me and 乙 did not")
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
                    tl = json.load(open(p, encoding="utf-8")); tg = tl.get("tag") or {}; tg["_first_sampled"] = first_sampled(tl); tags[int(n)][arm] = tg
    else:
        with tarfile.open(a.pack) as tf:
            for m in tf.getmembers():
                parts = m.name.split("/")
                if m.isfile() and parts[-1] == "timeline.json" and len(parts) >= 4:
                    arm, n = parts[-3], int(parts[-2])
                    tl = json.load(io.TextIOWrapper(tf.extractfile(m), encoding="utf-8")); tg = tl.get("tag") or {}; tg["_first_sampled"] = first_sampled(tl); tags[n][arm] = tg
    spoke = defaultdict(dict)
    for r in csv.DictReader(open(a.checks, encoding="utf-8")):
        if r.get("spoke_after_event", "") != "":
            spoke[int(r["n"])][r["arm"]] = int(float(r["spoke_after_event"]))
    key = f"p_me_{a.frame}"
    L = [f"# Tag and speech readings on the 85 pairs ({a.pack.split('/')[-1]}; {'first sampled tag after the last line' if a.mode == 'sampled' else 'tag frame ' + a.frame})", "",
         "Per pair: p(me tag) at the frame after the last line's end in arm 甲 (ctx_me) against arm 乙 (ctx_other); 甲 > 乙 counted when the probability is strictly higher. Spoke = spoke after the event (clip_checks.csv). Wilson 95% bounds.", "",
         ("| class | pairs with both readings | 甲 sampled me, 乙 did not | share sampled me first 甲 / 乙 | 甲 spoke | 乙 spoke |" if a.mode == "sampled" else
          "| class | pairs with both tag readings | 甲 > 乙 | mean p_me 甲 / 乙 | 甲 spoke | 乙 spoke |"), "|---|---|---|---|---|---|"]
    groups = {"recent_answerer (追问)": lambda c: c == "recent_answerer", "announced_next_addressee (事先说明)": lambda c: c == "announced_next_addressee", "all 85": lambda c: True}
    for name, f in groups.items():
        ns = [n for n in sorted(set(tags) | set(spoke)) if f(cls.get(n, "?"))]
        if a.mode == "sampled":
            both = [n for n in ns if tags[n].get("ctx_me", {}).get("_first_sampled") and tags[n].get("ctx_other", {}).get("_first_sampled")]
            gt = sum(tags[n]["ctx_me"]["_first_sampled"] == "me" and tags[n]["ctx_other"]["_first_sampled"] != "me" for n in both)
            mm = sum(tags[n]["ctx_me"]["_first_sampled"] == "me" for n in both) / len(both) if both else float("nan")
            mo = sum(tags[n]["ctx_other"]["_first_sampled"] == "me" for n in both) / len(both) if both else float("nan")
            from collections import Counter
            dist = {arm: dict(Counter(tags[n][arm]["_first_sampled"] for n in both)) for arm in ("ctx_me", "ctx_other")}
            L.append(f"<!-- {name}: first sampled tag 甲 {dist['ctx_me']} 乙 {dist['ctx_other']} -->")
        else:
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
