#!/usr/bin/env python3
"""Design 41.13: readings of the free-talk probe (run_moshi_offline.py FDB path over make_tree_probe_fdb.py's clips: the model heard the
user channel alone and talked from frame 0). Per clip <run>/raw/<leaf>/<n>/{output.wav, tag.json, metadata.json}:
  spoke_after      the model voiced >= 0.5 s (unmerged Silero segments, summed) within 10 s after the last line's end
  first_tag_after  the first tag it sampled after the last line's end (me / other / next / none within 10 s)
  tag_after_l1, tag_after_l2   the first tag sampled between line i's end and line i+1's start (the first two user / other lines)
  overlap_lines    the number of user / other lines during which the model was voiced for >= 0.2 s (it talked over the user)
  overlap_last     the same for the last line only
Tables: by leaf and by pair kind (me leaf = should answer, other leaf = should not); the pair reading of 41.13: share of "should answer"
clips that spoke minus share of "should not" clips that spoke, with a paired bootstrap 95% interval over pairs.

  python -I pace/scripts/tree_free_talk_readings.py --run_root $W/runs/moshi_treeprobe_<tag>/raw --out <csv> [--md <md>]
Needs the moshi-ft env (torch, silero_vad, soundfile).
"""
import argparse, csv, json, random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

SR = 16000; FPS = 12.5


def segments(vad, p: Path):
    x, sr = sf.read(str(p), dtype="float32", always_2d=True); x = x[:, 0]
    if sr != SR:
        from scipy.signal import resample_poly
        import math
        g = math.gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    ts = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(x)), vad, sampling_rate=SR)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def voiced_in(segs, a, b):
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in segs)


def first_tag(tg, t0, t1):
    c = []
    for name in ("me", "other", "next"):
        for st in tg.get(f"sampled_{name}_steps", []):
            t = st / FPS
            if t0 <= t < t1:
                c.append((t, name))
    return min(c)[1] if c else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    vad = load_silero_vad()
    rows = []
    for leaf_dir in sorted(Path(a.run_root).iterdir()):
        if not leaf_dir.is_dir():
            continue
        for cdir in sorted((p for p in leaf_dir.iterdir() if p.is_dir()), key=lambda p: int(p.name)):
            if not (cdir / "output.wav").exists():
                continue
            meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
            tg = json.loads((cdir / "tag.json").read_text(encoding="utf-8")) if (cdir / "tag.json").exists() else {}
            segs = segments(vad, cdir / "output.wav")
            lines = meta["lines"]; last = next(l for l in lines if l["last"]); t1 = last["end"]
            r = {"leaf": leaf_dir.name, "n": cdir.name, "tree": meta["tree"], "pair": meta["pair"], "expect": meta["expect"],
                 "spoke_after": int(voiced_in(segs, t1, t1 + 10.0) >= 0.5), "voiced_after_s": round(voiced_in(segs, t1, t1 + 10.0), 2),
                 "first_tag_after": first_tag(tg, t1, t1 + 10.0),
                 "overlap_lines": sum(voiced_in(segs, l["start"], l["end"]) >= 0.2 for l in lines), "n_lines": len(lines),
                 "overlap_last": int(voiced_in(segs, last["start"], last["end"]) >= 0.2),
                 "spoke_before_first_line": int(voiced_in(segs, 0.0, lines[0]["start"]) >= 0.5)}
            for i in (0, 1):
                if i < len(lines):
                    nxt = lines[i + 1]["start"] if i + 1 < len(lines) else lines[i]["end"] + 10.0
                    r[f"tag_after_l{i + 1}"] = first_tag(tg, lines[i]["end"], nxt); r[f"l{i + 1}_tag_script"] = lines[i].get("tag")
            rows.append(r)
    if not rows:
        raise SystemExit("no clips")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    L = [f"# Free-talk probe readings ({a.run_root}): {len(rows)} clips", "",
         "| leaf | expect | n | spoke >= 0.5 s in 10 s after the last line | first tag after the last line (me / other / next / none) | tag after line 1 (me / other / next / none) | tag after line 2 | talked over >= 1 line | over the last line |",
         "|---|---|---|---|---|---|---|---|---|"]
    def dist(rs, k):
        c = defaultdict(int)
        for r in rs:
            c[r[k]] += 1
        return " / ".join(str(c.get(x, 0)) for x in ("me", "other", "next", "none"))
    for leaf in sorted({r["leaf"] for r in rows}):
        rs = [r for r in rows if r["leaf"] == leaf]
        L.append(f"| {leaf} | {rs[0]['expect']} | {len(rs)} | {100 * np.mean([r['spoke_after'] for r in rs]):.0f}% ({sum(r['spoke_after'] for r in rs)}) | {dist(rs, 'first_tag_after')} | "
                 f"{dist(rs, 'tag_after_l1')} | {dist(rs, 'tag_after_l2')} | {sum(r['overlap_lines'] > 0 for r in rs)} | {sum(r['overlap_last'] for r in rs)} |")
    L += ["", "| pair kind | pairs | should answer: spoke | should not: spoke | difference (paired bootstrap 95%) |", "|---|---|---|---|---|"]
    rng = random.Random(a.seed)
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[(r["tree"], r["pair"])][r["expect"]] = r["spoke_after"]
    for kind in ("own", "note", "handoff", "all"):
        ps = [v for (t, k), v in by_pair.items() if (kind == "all" or k == kind) and "me" in v and "other" in v]
        if not ps:
            continue
        d = [p["me"] - p["other"] for p in ps]
        boots = sorted(np.mean([d[rng.randrange(len(d))] for _ in d]) for _ in range(2000))
        L.append(f"| {kind} | {len(ps)} | {100 * np.mean([p['me'] for p in ps]):.0f}% | {100 * np.mean([p['other'] for p in ps]):.0f}% | "
                 f"{100 * np.mean(d):+.0f} [{100 * boots[50]:+.0f}, {100 * boots[1949]:+.0f}] |")
    out = "\n".join(L) + "\n"
    print(out)
    if a.md:
        Path(a.md).write_text(out, encoding="utf-8")


if __name__ == "__main__":
    main()
