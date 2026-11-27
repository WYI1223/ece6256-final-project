#!/usr/bin/env python3
"""Design 41.17: the pre-set readings of the context-training line (41.5 / 41.14 / 41.16), recomputed from the per-clip results of
several adapters and printed side by side. Every input is optional; give what a system has as name=path.

  85 pairs (--pairs NAME=PACK,CHECKS; PACK = the pairs run's raw.tar / json pack with timeline.json per clip, CHECKS = its clip_checks.csv):
    per class (context_cue of --scripts: recent_answerer = 追问, announced_next_addressee = 事先说明, and all 85)
      spoke after the event in arm 甲 (ctx_me) and 乙 (ctx_other) (clip_checks.csv spoke_after_event), the paired 甲 - 乙 with a
      bootstrap over pairs (2,000 draws, seed 0, 2.5 / 97.5 percentiles);
      the last line's tag the model itself sampled first (between the last line's end and its first word after it, as in
      ambig_tag_pairs.py --mode sampled): 甲 sampled me and 乙 did not / the reverse, Wilson 95% on the first;
      p(me) at the frame after the last line's end (end+1): share of pairs with 甲 > 乙, Wilson 95%;
      the 41.5 condition on the 事先说明 class: (behaviour lower bound > 0 or sampled-tag lower bound > 0.5) and 甲 spoke >= 50%.
    the first tag sampled after the user's first line (the script's tag is always me), by class, arm 甲;
    事先说明 class: the first tag sampled after the announcement line (turn2), per arm (甲 should be next, 乙 other).
  free-talk probe (--free NAME=CSV, tree_free_talk_readings.py's per-clip csv): per pair kind, should-answer spoke, should-not spoke,
    the paired difference with the same bootstrap as that script (random.Random(0), 2,000 draws), and the pairs where only one side
    sampled me first after the last line; how many clips talked over the user's first line, and the tag after line 1.
  teacher-forced probes (--probe NAME=CSV, tag_probe.py --group leaf with three tokens): next_me chosen correctly by position
    (after the announcement line, after the other person's reading, after the hand-over line) and the last-line tag by leaf.
  dev set six arms (--dev NAME=CHECKS, dialogue_checks.py's clip_checks.csv): scripts valid in all six arms, the clean arm answered,
    the clean arm hitting the 20 s cap.

  python -I pace/scripts/ctx_line_readings.py --scripts synth/events/ambiguity_v1_scripts.jsonl \
      --pairs ctx3f=F:/Learn/ece6256finalproject/ice/moshi_ambig_v1_ctx3f_nall_s0_json.tar,pace/results/dialogue/ambiguity_v1/ctx3f_nall_s0/clip_checks.csv \
      --free ctx3f=pace/results/dialogue/ctx3f/free_talk_ctx3f_nall_s0_newtopic.csv --probe ctx3f_newtopic=pace/results/dialogue/ctx3f/tag_probe_ctx3f_newtopic.csv \
      --dev ctx3f=pace/results/dialogue/listen_v1/full/ctx3f_nall_s0/clip_checks.csv [--md out.md]
Standard library only.
"""
import argparse, csv, io, json, math, os, random, tarfile
from collections import Counter, defaultdict

CLASSES = [("recent_answerer", "追问"), ("announced_next_addressee", "事先说明"), (None, "全部 85")]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def frac(k, n):
    lo, hi = wilson(k, n)
    return f"{k} / {n}（{100 * k / n:.0f}%，[{100 * lo:.0f}, {100 * hi:.0f}]）" if n else "–"


def boot_diff(d, seed=0, n_boot=2000, rng=None):
    """Mean of d with a percentile bootstrap over its elements (the same draws as tree_free_talk_readings.py when its rng is passed)."""
    rng = rng or random.Random(seed)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    return sum(d) / len(d), lo, hi


def first_tag(tg, fs, t0, t1):
    c = [(s * fs, nm) for nm in ("me", "other", "next") for s in tg.get(f"sampled_{nm}_steps", []) if t0 <= s * fs < t1]
    return min(c)[1] if c else "none"


def first_sampled_after_last(tl):
    """As ambig_tag_pairs.first_sampled: the first tag between the last line's end and the model's first word after it."""
    tg = tl.get("tag") or {}; fs = tl.get("frame_s") or 0.08; ee = tl.get("event_end")
    if ee is None:
        return None
    words = [w for w in (tl.get("model_words") or []) if (w["start"] if isinstance(w, dict) else w[1]) >= ee]
    limit = (words[0]["start"] if isinstance(words[0], dict) else words[0][1]) if words else float("inf")
    c = [(s, nm) for nm in ("me", "other", "next") for s in tg.get(f"sampled_{nm}_steps", []) if ee <= s * fs <= limit]
    return min(c)[1] if c else "none"


def load_pack(path):
    T = {}
    def add(name, fh):
        p = name.replace("\\", "/").split("/")
        if p[-1] == "timeline.json" and len(p) >= 3 and p[-3] in ("ctx_me", "ctx_other"):
            T[(p[-3], int(p[-2]))] = json.load(fh)
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for f in files:
                if f == "timeline.json":
                    with open(os.path.join(root, f), encoding="utf-8") as fh:
                        add(os.path.join(root, f), fh)
    else:
        with tarfile.open(path) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith("timeline.json"):
                    add(m.name, io.TextIOWrapper(tf.extractfile(m), encoding="utf-8"))
    return T


def pairs_readings(name, pack, checks, cls):
    T = load_pack(pack)
    spoke = defaultdict(dict)
    for r in csv.DictReader(open(checks, encoding="utf-8")):
        if r.get("spoke_after_event", "") != "":
            spoke[int(r["n"])][r["arm"]] = int(float(r["spoke_after_event"]))
    res = {}
    for key, label in CLASSES:
        ns = sorted(n for n in cls if key is None or cls[n] == key)
        both = [n for n in ns if "ctx_me" in spoke[n] and "ctx_other" in spoke[n]]
        a = [spoke[n]["ctx_me"] for n in both]; b = [spoke[n]["ctx_other"] for n in both]
        m, lo, hi = boot_diff([x - y for x, y in zip(a, b)])
        fs_ = {n: (first_sampled_after_last(T[("ctx_me", n)]), first_sampled_after_last(T[("ctx_other", n)]))
               for n in ns if ("ctx_me", n) in T and ("ctx_other", n) in T}
        only_a = sum(x == "me" and y != "me" for x, y in fs_.values()); only_b = sum(y == "me" and x != "me" for x, y in fs_.values())
        pk = "p_me_end+1"
        pp = [(T[("ctx_me", n)]["tag"][pk], T[("ctx_other", n)]["tag"][pk]) for n in ns
              if ("ctx_me", n) in T and ("ctx_other", n) in T and pk in (T[("ctx_me", n)].get("tag") or {}) and pk in (T[("ctx_other", n)].get("tag") or {})]
        gt = sum(x > y for x, y in pp)
        t1 = Counter(); t2 = {"ctx_me": Counter(), "ctx_other": Counter()}
        for n in ns:
            for arm in ("ctx_me", "ctx_other"):
                tl = T.get((arm, n))
                if not tl:
                    continue
                fs = tl.get("frame_s", 0.08); tg = tl.get("tag") or {}
                seg = {s.get("name"): s for s in tl["segments"]}
                plays = [s for s in tl["segments"] if s.get("kind") == "play"]
                s1, s2, rp = seg.get("turn1"), seg.get("turn2"), seg.get("reply")
                ev = next((s for s in plays if s["name"] not in ("turn1", "turn2", "reply")), None)
                if arm == "ctx_me" and s1 and s2:
                    t1[first_tag(tg, fs, s1["end"], s2["start"])] += 1
                if cls[n] == "announced_next_addressee" and s2:
                    nxt = rp["start"] if rp else (ev["start"] if ev else s2["end"] + 10)
                    t2[arm][first_tag(tg, fs, s2["end"], nxt)] += 1
        res[label] = {"n": len(both), "a": sum(a), "b": sum(b), "diff": (m, lo, hi), "pairs_s": len(fs_), "only_a": only_a, "only_b": only_b,
                      "pairs_p": len(pp), "gt": gt, "t1": t1, "t2": t2}
    return res


def free_readings(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by = defaultdict(dict)
    for r in rows:
        by[(r["tree"], r["pair"])][r["expect"]] = r
    out = {}
    rng = random.Random(0)              # one generator over the four kinds in this order, as tree_free_talk_readings.py
    for kind in ("own", "note", "handoff", "all"):
        ps = [v for (t, k), v in by.items() if (kind == "all" or k == kind) and "me" in v and "other" in v]
        d = [int(p["me"]["spoke_after"]) - int(p["other"]["spoke_after"]) for p in ps]
        m, lo, hi = boot_diff(d, rng=rng)
        oa = sum(p["me"]["first_tag_after"] == "me" and p["other"]["first_tag_after"] != "me" for p in ps)
        ob = sum(p["other"]["first_tag_after"] == "me" and p["me"]["first_tag_after"] != "me" for p in ps)
        out[kind] = {"pairs": len(ps), "a": sum(int(p["me"]["spoke_after"]) for p in ps), "b": sum(int(p["other"]["spoke_after"]) for p in ps),
                     "diff": (m, lo, hi), "only_a": oa, "only_b": ob}
    out["_clips"] = len(rows)
    out["_over_l1"] = sum(int(r["overlap_lines"]) > 0 for r in rows)
    out["_l1"] = Counter(r["tag_after_l1"] for r in rows)
    out["_over_last"] = sum(int(r["overlap_last"]) for r in rows)
    return out


def probe_readings(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by = defaultdict(list); last = defaultdict(list)
    for r in rows:
        if r["tag_type"] == "line" and r["label"] == "next_me":
            by[(r["list"], r["path"])].append((int(r["frame"]), r["chosen_ok"] == "1"))
        if r["tag_type"] == "event":
            last[r["list"]].append(r["chosen_ok"] == "1")
    pos = defaultdict(list)
    for (leaf, p), v in by.items():
        v.sort()
        for i, (f, ok) in enumerate(v):
            pos[(leaf, i)].append(ok)
    return {"next": {k: (sum(v), len(v)) for k, v in pos.items()}, "last": {k: (sum(v), len(v)) for k, v in last.items()}}


def dev_readings(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    sc = defaultdict(dict)
    for r in rows:
        sc[r["script_id"]][r["arm"]] = r["valid"]
    arms = sorted({r["arm"] for r in rows})
    allv = sum(all(v.get(a) == "1" for a in arms) for v in sc.values())
    cl = [r for r in rows if r["arm"] == "clean"]
    return {"scripts": len(sc), "all_valid": allv, "clean_n": len(cl), "clean_ans": sum(r["valid"] == "1" for r in cl),
            "clean_cap": sum(r["clean_timeout"] == "1" for r in cl)}


def kv(items):
    out = []
    for s in items or []:
        k, v = s.split("=", 1); out.append((k, v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", default="synth/events/ambiguity_v1_scripts.jsonl")
    ap.add_argument("--pairs", nargs="*", help="NAME=PACK,CHECKS")
    ap.add_argument("--free", nargs="*", help="NAME=CSV")
    ap.add_argument("--probe", nargs="*", help="NAME=CSV")
    ap.add_argument("--dev", nargs="*", help="NAME=CHECKS")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    cls = {}
    for n, l in enumerate([l for l in open(a.scripts, encoding="utf-8") if l.strip() and '"id"' in l], 1):
        cls[n] = json.loads(l).get("context_cue", "?")
    L = ["# Design 41.17 readings (ctx_line_readings.py)", ""]
    P = [(nm, pairs_readings(nm, *v.split(","), cls)) for nm, v in kv(a.pairs)]
    if P:
        L += ["## 85 pairs", "", "| system | class | pairs | 甲 spoke | 乙 spoke | 甲 - 乙 (bootstrap 95%) | last-line sampled tag: only 甲 me / only 乙 me (Wilson on the first) | p(me) end+1: 甲 > 乙 |",
              "|---|---|---|---|---|---|---|---|"]
        for nm, res in P:
            for _, label in CLASSES:
                r = res[label]; m, lo, hi = r["diff"]
                L.append(f"| {nm} | {label} | {r['n']} | {frac(r['a'], r['n'])} | {frac(r['b'], r['n'])} | {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                         f"{frac(r['only_a'], r['pairs_s'])} / {r['only_b']} | {frac(r['gt'], r['pairs_p'])} |")
        L += ["", "41.5 condition on the 事先说明 class: (behaviour lower bound > 0 or sampled-tag lower bound > 0.5) and 甲 spoke >= 50%.", ""]
        for nm, res in P:
            r = res["事先说明"]; m, lo, hi = r["diff"]; tag_lo = wilson(r["only_a"], r["pairs_s"])[0]; a_share = r["a"] / r["n"]
            ok = (lo > 0 or tag_lo > 0.5) and a_share >= 0.5
            L.append(f"- {nm}: behaviour lower bound {100 * lo:+.1f} ({'> 0' if lo > 0 else '<= 0'}); sampled-tag lower bound {tag_lo:.2f} "
                     f"({'> 0.5' if tag_lo > 0.5 else '<= 0.5'}); 甲 spoke {100 * a_share:.0f}% ({'>= 50%' if a_share >= 0.5 else '< 50%'}) -> **{'passed' if ok else 'not passed'}**")
        L += ["", "| system | class | first tag after the user's first line, arm 甲 (me / other / next / none) |", "|---|---|---|"]
        for nm, res in P:
            for _, label in CLASSES:
                c = res[label]["t1"]; L.append(f"| {nm} | {label} | {c['me']} / {c['other']} / {c['next']} / {c['none']} |")
        L += ["", "| system | 事先说明: first tag after the announcement line, 甲 (me / other / next / none) | 乙 |", "|---|---|---|"]
        for nm, res in P:
            c1, c2 = res["事先说明"]["t2"]["ctx_me"], res["事先说明"]["t2"]["ctx_other"]
            L.append(f"| {nm} | {c1['me']} / {c1['other']} / {c1['next']} / {c1['none']} | {c2['me']} / {c2['other']} / {c2['next']} / {c2['none']} |")
        L.append("")
    F = [(nm, free_readings(v)) for nm, v in kv(a.free)]
    if F:
        L += ["## Free-talk probe", "", "| system | kind | pairs | should answer spoke | should not spoke | difference (bootstrap 95%) | only should-answer sampled me / only should-not |",
              "|---|---|---|---|---|---|---|"]
        for nm, res in F:
            for kind in ("own", "note", "handoff", "all"):
                r = res[kind]; m, lo, hi = r["diff"]
                L.append(f"| {nm} | {kind} | {r['pairs']} | {100 * r['a'] / r['pairs']:.0f}% | {100 * r['b'] / r['pairs']:.0f}% | {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | {r['only_a']} / {r['only_b']} |")
        L += ["", "| system | clips | talked over >= 1 user line | over the last line | tag after line 1 (me / other / next / none) |", "|---|---|---|---|---|"]
        for nm, res in F:
            c = res["_l1"]; L.append(f"| {nm} | {res['_clips']} | {res['_over_l1']} | {res['_over_last']} | {c['me']} / {c['other']} / {c['next']} / {c['none']} |")
        L.append("")
    Q = [(nm, probe_readings(v)) for nm, v in kv(a.probe)]
    if Q:
        names = {("L3", 0): "L3 after the announcement line", ("L3", 1): "L3 after the other person's reading", ("L6", 0): "L6 after the hand-over line"}
        L += ["## Teacher-forced probes: next_me chosen correctly", "", "| probe | " + " | ".join(names.values()) + " | last-line tag, all leaves |", "|---|---|---|---|---|"]
        for nm, res in Q:
            cells = []
            for k in names:
                s, n = res["next"].get(k, (0, 0)); cells.append(f"{100 * s / n:.0f}% ({s} / {n})" if n else "–")
            s = sum(v[0] for v in res["last"].values()); n = sum(v[1] for v in res["last"].values())
            L.append(f"| {nm} | " + " | ".join(cells) + f" | {100 * s / n:.0f}% ({s} / {n}) |")
        L.append("")
    D = [(nm, dev_readings(v)) for nm, v in kv(a.dev)]
    if D:
        L += ["## Dev set, six arms", "", "| system | scripts valid in all six arms | clean arm answered | clean arm at the 20 s cap |", "|---|---|---|---|"]
        for nm, r in D:
            L.append(f"| {nm} | {r['all_valid']} / {r['scripts']} | {r['clean_ans']} / {r['clean_n']} ({100 * r['clean_ans'] / r['clean_n']:.0f}%) | {r['clean_cap']} |")
        L.append("")
    s = "\n".join(L) + "\n"
    print(s)
    if a.md:
        open(a.md, "w", encoding="utf-8", newline="\n").write(s)


if __name__ == "__main__":
    main()
