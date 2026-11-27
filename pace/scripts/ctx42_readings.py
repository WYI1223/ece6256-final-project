#!/usr/bin/env python3
"""Readings of design 42.3 item 1 (the dev probe, no judge) and of the rollout signal gate (42.1), from the rollouts.jsonl files of
pace/scripts/ctx_branch_rollouts.py. Paired bootstrap over pairs (n), seed 42, 10,000 draws; differences in percentage points.

  --probe NAME=<rollouts.jsonl>   plain runs (k = null) on probe 2: per pair kind and overall, should-answer spoke (ctx_me),
                                  should-not spoke (ctx_other), the difference; with --start NAME the change against that system
                                  (difference of differences, paired by n) and the 42.3 round rule
  --gate NAME=<rollouts.jsonl>... rollouts with K continuations: the share of clips whose group holds both outcomes (gate: >= 20%)
  python -I pace/scripts/ctx42_readings.py --probe ctx3f_s0=a/rollouts.jsonl ctx4p_s0=b/rollouts.jsonl --start ctx4p_s0:ctx3f_s0 --md out.md
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
KEY = "spoke_words"   # 42.1 / 42.3 (fixed after the smoke, before any training): word tokens only, tags not counted as speech

KINDS = ["own", "note", "handoff"]
NAMES = {"own": "追问 (own)", "note": "事先说明 (note)", "handoff": "交接 (handoff)", "all": "全部"}


def load(path):
    """rollouts.jsonl rows; "spoke_words" recomputed from the saved tokens where the row lacks it (runs started before the fix)."""
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    root = Path(path).parent
    need = [r for r in rows if "spoke_words" not in r]
    if need:
        from ctx_branch_rollouts import spoke_words
        for r in need:
            cdir = root / r["arm"] / str(r["n"])
            k = r.get("k")
            tl = json.loads((cdir / ("timeline.json" if k is None else f"timeline_{k}.json")).read_text(encoding="utf-8"))
            with np.load(cdir / "prefix.npz") as z:
                st, tk = z["steps"], z["tokens"]
            if k is not None:
                with np.load(cdir / f"branch_{k}.npz") as z:
                    st, tk = np.concatenate([st, z["steps"]]), np.concatenate([tk, z["tokens"]])
            r["word_speech_after_event_10s"], r["spoke_words"] = spoke_words(st, tk, tl)
    return rows


def boot(d, n_boot=10000, seed=42):
    if not d:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    m = sum(d) / len(d)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_boot))
    return 100 * m, 100 * bs[int(0.025 * n_boot)], 100 * bs[int(0.975 * n_boot) - 1]


def probe_pairs(rows):
    by = defaultdict(dict)
    for r in rows:
        if r.get("k") is None:
            by[str(r["n"])][r["arm"]] = r
    out = {}
    for n, v in by.items():
        if "ctx_me" in v and "ctx_other" in v:
            out[n] = {"kind": v["ctx_me"]["tree_pair"], "me": int(v["ctx_me"][KEY]), "other": int(v["ctx_other"][KEY])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", nargs="*", default=[])
    ap.add_argument("--start", nargs="*", default=[], help="SYSTEM:START pairs for the change and the round rule")
    ap.add_argument("--gate", nargs="*", default=[])
    ap.add_argument("--md", default=None)
    ap.add_argument("--g2", action="store_true", help="design 42b.3: the G2 verdict for every --probe system")
    ap.add_argument("--key", default="spoke_words", choices=["spoke_words", "spoke_after_event"], help="spoke_after_event = with the tag tokens (reported only)")
    a = ap.parse_args()
    global KEY
    KEY = a.key
    L = []
    probes = {}
    if a.probe:
        L += ["## Dev probe (probe 2, plain runs, " + KEY + "; paired bootstrap 10,000, seed 42)", "",
              "| system | kind | pairs | should answer spoke | should not spoke | difference [95%] |", "|---|---|---|---|---|---|"]
        for spec in a.probe:
            name, path = spec.split("=", 1)
            pp = probe_pairs(load(path))
            probes[name] = pp
            for kind in KINDS + ["all"]:
                sel = [v for v in pp.values() if kind == "all" or v["kind"] == kind]
                if not sel:
                    continue
                m, lo, hi = boot([v["me"] - v["other"] for v in sel])
                L.append(f"| {name} | {NAMES[kind]} | {len(sel)} | {100 * sum(v['me'] for v in sel) / len(sel):.0f}% | {100 * sum(v['other'] for v in sel) / len(sel):.0f}% | "
                         f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
        L.append("")
    if a.g2:
        L += ["## 42b.3 G2 (point >= +28, lower bound > +10, announced point >= +15; written before any 42b number)", ""]
        for name, pp in probes.items():
            m, lo, hi = boot([v["me"] - v["other"] for v in pp.values()])
            nm, nlo, nhi = boot([v["me"] - v["other"] for v in pp.values() if v["kind"] == "note"])
            ok = m >= 28 and lo > 10 and nm >= 15
            L.append(f"- {name}: all {m:+.1f} [{lo:+.1f}, {hi:+.1f}], announced {nm:+.1f} [{nlo:+.1f}, {nhi:+.1f}] -> G2 **{'pass' if ok else 'not passed'}**")
        L.append("")
    for spec in a.start:
        sysn, startn = spec.split(":", 1)
        p, s = probes[sysn], probes[startn]
        common = sorted(set(p) & set(s), key=int)
        dd = [(p[n]["me"] - p[n]["other"]) - (s[n]["me"] - s[n]["other"]) for n in common]
        m, lo, hi = boot(dd)
        allv = [p[n]["me"] - p[n]["other"] for n in common]
        am, alo, ahi = boot(allv)
        note = [p[n]["me"] - p[n]["other"] for n in common if p[n]["kind"] == "note"]
        nm, nlo, nhi = boot(note)
        if alo > 19 and nlo > 0:
            verdict = "停在这一轮（全部下界高于 +19，事先说明类下界高于 0）"
        elif m >= 10:
            verdict = "做第二轮（比起点提高不少于 10 点）"
        else:
            verdict = "这个起点停：在测试流程里拿自己的上文做偏好训练，也没有让它动起来"
        L += [f"**{sysn} 减 {startn}**（{len(common)} 对，差值之差）：{m:+.1f} [{lo:+.1f}, {hi:+.1f}]；{sysn} 全部 {am:+.1f} [{alo:+.1f}, {ahi:+.1f}]，"
              f"事先说明类 {nm:+.1f} [{nlo:+.1f}, {nhi:+.1f}]。按 42.3 第 1 条：**{verdict}**。", ""]
    if a.gate:
        L += ["## Rollout signal gate (42.1: clips whose K continuations hold both outcomes; gate 20%)", "",
              "| rollouts | clips | mixed | share | ctx_me spoke | ctx_other spoke | by kind (mixed / clips) |", "|---|---|---|---|---|---|---|"]
        for spec in a.gate:
            name, path = spec.split("=", 1)
            rows = []
            for p in path.split(","):
                rows += load(p)
            g = defaultdict(list)
            meta = {}
            for r in rows:
                if r.get("k") is not None:
                    g[(r["arm"], str(r["n"]))].append(int(r[KEY]))
                    meta[(r["arm"], str(r["n"]))] = r["tree_pair"]
            mixed = {k for k, v in g.items() if 0 < sum(v) < len(v)}
            sp = {arm: [x for k, v in g.items() if k[0] == arm for x in v] for arm in ("ctx_me", "ctx_other")}
            byk = ", ".join(f"{kind} {sum(1 for k in mixed if meta[k] == kind)} / {sum(1 for k in g if meta[k] == kind)}" for kind in KINDS)
            L.append(f"| {name} | {len(g)} | {len(mixed)} | {100 * len(mixed) / max(1, len(g)):.0f}% | {100 * sum(sp['ctx_me']) / max(1, len(sp['ctx_me'])):.0f}% | "
                     f"{100 * sum(sp['ctx_other']) / max(1, len(sp['ctx_other'])):.0f}% | {byk} |")
        L.append("")
    txt = "\n".join(L)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
