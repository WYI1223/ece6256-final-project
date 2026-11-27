#!/usr/bin/env python3
"""Tree leaves (design/dialogue_test.md 41 / 42.1) as clips of the 85-pair protocol, for the rollouts and the dev probe of design 42.
Each kept pair of a tree gives two clips with the same n: arm ctx_me (the leaf whose last line is for the assistant: L1 / L3 / L6) and
ctx_other (L2 / L4 / L5). A clip = the tree's prefix + the leaf, up to and including the last user line (the event); the assistant's
turns are not in the clip (the model speaks for itself) and the other person's reply to the last line is dropped (the 85 pairs have
none). The lines are the TTS of build_tree_samples.py (tts_trees_v1: user lines in the tree's user voice, the other person's in its
other voice), prepared as render_ambiguity.py prepares the 85 pairs: user lines prep_line at --level_db, the other person's lines
prep_reply r_far (--reply_far_db, one draw per line seeded by tree and key). Phrasings as ctx3f: --forms (forms2_final: the v2
wording where it was kept) or, for the new-phrasing probe, the held-out forms file.

Sets (design 42.1):
  train   every kept pair of the first --first trees, except every pair of a tree that has a pair in a probe list (--exclude_lists)
  probe   the pairs listed in --probe_lists (the trees_v1f_probe lists = probe 2: 101 pairs)
Layout: <out>/<set>/<arm>/<n>/script.json, lines/<key>.wav; <out>/<set>/pairs.jsonl (n, tree, pair kind, leaves, form); script.json
protocol {"mode": "tree", ...PROTOCOL of render_dialogue.py, quiet_s 0.6, quiet_cap_s 12, delay_s 1.0}, "items" (user / other lines in
order), "event" (the last line), "expect" (me / other).

  python -I synth/scripts/render_tree_protocol.py --trees synth/events/context_trees_v1_kept.jsonl \
      --forms synth/events/context_trees_v1_forms2_final.jsonl --tts <tts_trees_v1>/manifest.jsonl --path_map /home/...=F:/... \
      --set train --exclude_lists <probe me/other lists> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tree_samples as bts  # noqa: E402
from render_dialogue import PROTOCOL, prep_line, prep_reply  # noqa: E402
from render_set import SR  # noqa: E402

ME_LEAF = {"own": "L1", "note": "L3", "handoff": "L6"}
OTHER_LEAF = {"own": "L2", "note": "L4", "handoff": "L5"}


def pairs_in_lists(paths):
    s = set()
    for p in paths:
        for l in Path(p).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                s.add((r["script_id"], r.get("tree_pair")))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trees", required=True)
    ap.add_argument("--forms", default=None, help="forms file (forms2_final for train / probe 2, forms2_heldout_final for probe 3)")
    ap.add_argument("--tts", required=True, help="tts_trees_v1 manifest.jsonl")
    ap.add_argument("--path_map", default=None, help="OLD=NEW prefix replacement for the manifest's wav paths (rendering off ICE)")
    ap.add_argument("--set", required=True, choices=["train", "probe"])
    ap.add_argument("--first", type=int, default=400)
    ap.add_argument("--exclude_lists", nargs="*", default=[], help="train: probe lists whose trees are left out whole")
    ap.add_argument("--probe_lists", nargs="*", default=[], help="probe: the lists that name the probe pairs")
    ap.add_argument("--only_forms", action="store_true", help="probe: keep only the pairs the forms file rewords (the new-phrasing probe)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--level_db", type=float, default=-16.0)
    ap.add_argument("--reply_far_db", type=float, default=-8.0)
    ap.add_argument("--delay_s", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    trees = bts.load_trees(Path(a.trees), a.first)
    if a.forms:
        bts.FORMS.update(bts.load_forms(a.forms, trees))
    man = {}
    old, new = (a.path_map.split("=", 1) if a.path_map else (None, None))
    for l in Path(a.tts).read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if old:
                r["path"] = r["path"].replace(old, new)
            man[(r["event_id"], r["key"], r["voice"])] = r
    if a.set == "train":
        ex = {t for t, _ in pairs_in_lists(a.exclude_lists)}
        want = [(t, p) for t in trees for p in bts.kept_pairs(t) if t["id"] not in ex]
    else:
        listed = pairs_in_lists(a.probe_lists)
        want = [(t, p) for t in trees for p in bts.kept_pairs(t) if (t["id"], p) in listed]
    out = Path(a.out) / a.set
    out.mkdir(parents=True, exist_ok=True)
    proto = dict(PROTOCOL)
    proto.update({"mode": "tree", "quiet_s": 0.6, "quiet_cap_s": 12.0, "delay_s": a.delay_s})
    stats, rows = Counter(), []
    n = 0
    for t, pname in want:
        tid = t["id"]
        leaves = {"ctx_me": ME_LEAF[pname], "ctx_other": OTHER_LEAF[pname]}
        if a.only_forms and not all(leaves[k] in (bts.FORMS.get(tid) or {}) for k in leaves):
            stats["skipped: no new phrasing"] += 1
            continue
        clips = {}
        try:
            for arm, leaf in leaves.items():
                its = bts.items_of(t, leaf)
                seq, ev = [], None
                for it in its:
                    if it["who"] == "assistant":
                        continue
                    if it.get("last"):
                        ev = it
                        break
                    seq.append(it)
                assert ev is not None and ev["who"] == "user", (tid, leaf)
                parts = []
                for it in seq + [ev]:
                    if it["who"] == "user":
                        r = man.get((tid, it["key"], "same"))
                        if r is None:
                            raise KeyError(f"{tid} {it['key']} (user)")
                        y = prep_line(Path(r["path"]), a.level_db)
                    else:
                        r = man.get((tid, "rep_" + it["key"], "other"))
                        if r is None:
                            raise KeyError(f"{tid} {it['key']} (other)")
                        rng = random.Random(int(hashlib.sha1(f"{tid}|{it['key']}|r_far|{a.seed}".encode()).hexdigest()[:8], 16))
                        y, _, _ = prep_reply(Path(r["path"]), a.level_db, "r_far", a.reply_far_db, rng)
                    parts.append((it, y))
                clips[arm] = (leaf, parts)
        except KeyError as e:
            stats["pair dropped: TTS line missing"] += 1
            print("  missing", e, file=sys.stderr)
            continue
        n += 1
        form = "v2" if any(it.get("form") == "v2" for _, parts in clips.values() for it, _ in parts) else "v1"
        for arm, (leaf, parts) in clips.items():
            d = out / arm / str(n)
            (d / "lines").mkdir(parents=True, exist_ok=True)
            items = []
            for it, y in parts[:-1]:
                sf.write(d / "lines" / f"{it['key']}.wav", y, SR, subtype="PCM_16")
                items.append({"who": it["who"], "name": it["key"], "text": it["text"], "file": f"lines/{it['key']}.wav", "dur": round(len(y) / SR, 3), "tag": it.get("tag"),
                              **({"kind": it["kind"]} if it.get("kind") else {})})
            evi, evy = parts[-1]
            sf.write(d / "lines" / "ev_last.wav", evy, SR, subtype="PCM_16")
            sj = {"script_id": tid, "n": n, "arm": arm, "cond": "default", "leaf": leaf, "tree_pair": pname, "expect": "me" if arm == "ctx_me" else "other",
                  "form": form, "topic": t.get("topic"), "third_party": t.get("third_party"), "names": t.get("names"), "items": items,
                  "event": {"name": "ev_last", "text": evi["text"], "file": "lines/ev_last.wav", "dur": round(len(evy) / SR, 3), "tts_key": evi["key"]},
                  "protocol": proto, "level_db": a.level_db, "sr": SR, "design": "design/dialogue_test.md 42.1"}
            (d / "script.json").write_text(json.dumps(sj, ensure_ascii=False, indent=1), encoding="utf-8")
        rows.append({"n": n, "tree": tid, "pair": pname, "me_leaf": leaves["ctx_me"], "other_leaf": leaves["ctx_other"], "form": form})
        stats[f"pairs ({pname})"] += 1
    with open(out / "pairs.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = {"design": "design/dialogue_test.md 42.1", "set": a.set, "trees": a.trees, "forms": a.forms, "pairs": len(rows), "stats": dict(stats),
            "excluded_trees": len({t for t, _ in pairs_in_lists(a.exclude_lists)}) if a.set == "train" else 0, "protocol": proto}
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
