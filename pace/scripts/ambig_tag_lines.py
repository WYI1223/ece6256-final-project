#!/usr/bin/env python3
"""Design 41.16: on the 85 pairs, which tag the model sampled after the FIRST user line (turn1; the script's tag is always "me": the user
addresses the assistant by name) and, for the announced_next_addressee class, after the announcement line (turn2) and after the other
person's reading (reply), per arm. Reads the pairs run's raw.tar (timeline.json per clip: segments, tag.sampled_*_steps).

  python -I pace/scripts/ambig_tag_lines.py --pack F:/Learn/ece6256finalproject/ice/moshi_ambig_v1_<tag>_json.tar --scripts synth/events/ambiguity_v1_scripts.jsonl [--md out.md]
"""
import argparse, io, json, tarfile
from collections import Counter, defaultdict


def first_tag(tg, fs, t0, t1):
    c = [(s * fs, nm) for nm in ("me", "other", "next") for s in tg.get(f"sampled_{nm}_steps", []) if t0 <= s * fs < t1]
    return min(c)[1] if c else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    cls = {}
    for n, l in enumerate([l for l in open(a.scripts, encoding="utf-8") if l.strip() and '"id"' in l], 1):
        cls[n] = json.loads(l).get("context_cue")
    T = {}
    with tarfile.open(a.pack) as tf:
        for m in tf.getmembers():
            p = m.name.split("/")
            if m.isfile() and p[-1] == "timeline.json":
                T[(p[-3], int(p[-2]))] = json.load(io.TextIOWrapper(tf.extractfile(m), encoding="utf-8"))
    out = defaultdict(Counter)
    for (arm, n), tl in T.items():
        fs = tl.get("frame_s", 0.08); tg = tl.get("tag") or {}
        segs = {s.get("name"): s for s in tl["segments"]}
        order = [s for s in tl["segments"] if s.get("kind") == "play"]
        t1 = segs.get("turn1"); t2 = segs.get("turn2"); rp = segs.get("reply"); ev = next((s for s in order if s["name"] not in ("turn1", "turn2", "reply")), None)
        if t1 and t2:
            out[("all", arm, "after turn1 (script: me)")][first_tag(tg, fs, t1["end"], t2["start"])] += 1
        if cls.get(n) == "announced_next_addressee" and t2:
            nxt = rp["start"] if rp else (ev["start"] if ev else t2["end"] + 10)
            out[("announced", arm, "after turn2 (the announcement)")][first_tag(tg, fs, t2["end"], nxt)] += 1
            if rp and ev:
                out[("announced", arm, "after the other person's reading")][first_tag(tg, fs, rp["end"], ev["start"])] += 1
    L = [f"# Sampled tags after the earlier lines, 85 pairs ({a.pack.split('/')[-1]})", "", "| class | arm | after which line | me | other | next | none |", "|---|---|---|---|---|---|---|"]
    for k in sorted(out):
        c = out[k]; L.append(f"| {k[0]} | {k[1]} | {k[2]} | {c['me']} | {c['other']} | {c['next']} | {c['none']} |")
    s = "\n".join(L) + "\n"; print(s)
    if a.md:
        open(a.md, "w", encoding="utf-8", newline="\n").write(s)


if __name__ == "__main__":
    main()
