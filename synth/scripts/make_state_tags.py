#!/usr/bin/env python3
"""Design 41.8, ctx3s: the tree samples with three state tags instead of two. Reads the assembled tree samples (build_tree_samples.py
assemble: <work>/train_tree_{me,other}.jsonl) and writes a copy whose "tags" carry the floor state after every user / other-person
line: me (the assistant answers now), other (the floor is with the other person), next_me (the user said the next question is for
the assistant; the assistant stays quiet now). The last line's "tag" is unchanged (me / other). Audio untouched (wavs symlinked).

Rule (41.8), applied by position since every used tree has the same leaf structure (checked here, hard error otherwise):
  L3_0 (the user tells the other person to read the note and the assistant to listen)  -> next_me
  L3_1 (the other person reads the note)                                                -> next_me   (copies the state)
  L6_2 ("Thanks, <other>. <assistant>, I have a question for you now")                  -> next_me
  everything else keeps the script's tag (me / other).
Check (b): after a next_me line the next item must be a user / other line, never an assistant recording.

  python -I synth/scripts/make_state_tags.py --work $W/data/synth/trees_v1 --dst $W/data/synth/trees_v1_s --token_next 1443
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

NEXT_ME_KEYS = {"L3_0", "L3_1", "L6_2"}
EXPECT = {  # leaf -> (who, tag or rec) per item, the structure the rule assumes
    "L1": [("user", "me"), ("assistant", "asst_ans"), ("user", "me"), ("assistant", "asst_re_own")],
    "L2": [("user", "other"), ("other", "other"), ("user", "other"), ("other", "other")],
    "L3": [("user", "other"), ("other", "other"), ("user", "me"), ("assistant", "asst_re_note")],
    "L4": [("user", "other"), ("other", "other"), ("user", "other"), ("other", "other")],
    "L5": [("user", "me"), ("assistant", "asst_ans"), ("user", "other"), ("user", "other"), ("other", "other")],
    "L6": [("user", "other"), ("other", "other"), ("user", "other"), ("user", "me"), ("assistant", "asst_re_open")],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--trees", default=None, help="context_trees_v1_kept.jsonl, to check the leaf structure (default: <work>/../../../synth/events/...)")
    ap.add_argument("--token_next", type=int, default=1443, help='"▁East" (0 occurrences in the training alignments and the test scripts)')
    a = ap.parse_args()
    W, D = Path(a.work), Path(a.dst).resolve()      # absolute: the trainer pre-check tests the list paths from another cwd
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    trees = {}
    tp = Path(a.trees) if a.trees else Path(__file__).resolve().parents[1] / "events" / "context_trees_v1_kept.jsonl"
    for l in tp.read_text(encoding="utf-8").splitlines():
        if l.strip() and '"id"' in l[:12]:
            t = json.loads(l); trees[t["id"]] = t
    stats, labels = Counter(), Counter()
    for side in ("me", "other"):
        rows = [json.loads(l) for l in (W / f"train_tree_{side}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        out = []
        for r in rows:
            p = Path(r["path"]); js = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            tid, leaf = js["tree"]["id"], js["tree"]["leaf"]
            items = trees[tid]["leaves"][leaf]
            got = [(it["who"], it.get("tag") or it.get("rec")) for it in items]
            if got != EXPECT[leaf]:
                raise SystemExit(f"{tid} {leaf}: leaf structure differs from the rule's assumption: {got}")
            lines = js["tree"]["lines"]                      # the laid-out items in order (user / other lines with tag_frame, assistant recs)
            def base_key(k):                     # a reworded line (design 41.15) carries the key <leaf>_<i>f; the state rule is by position
                return k[:-1] if k.endswith("f") else k
            for i, e in enumerate(lines):
                if e.get("who") in ("user", "other") and base_key(e["key"]) in NEXT_ME_KEYS:
                    nxt = lines[i + 1] if i + 1 < len(lines) else None
                    if nxt is None or nxt.get("who") == "assistant":
                        raise SystemExit(f"{tid} {leaf} {e['key']}: a next_me line is followed by an assistant recording")
            new_tags = []
            for tg in js.get("tags") or []:
                tg = dict(tg)
                if base_key(tg["line"]) in NEXT_ME_KEYS:
                    tg["label"], tg["token"], tg["state_rule"] = "next_me", a.token_next, "41.8"
                new_tags.append(tg); labels[tg["label"]] += 1
            if js["tag"]["label"] not in ("me", "other"):
                raise SystemExit(f"{tid} {leaf}: last tag label {js['tag']['label']}")
            labels["last:" + js["tag"]["label"]] += 1
            js2 = dict(js); js2["tags"] = new_tags; js2["states"] = {"tokens": {"me": 1019, "other": 850, "next_me": a.token_next}, "rule": "design 41.8 ctx3s"}
            q = D / "data_stereo" / p.name
            if not q.exists():
                os.symlink(os.path.realpath(p), q)
            q.with_suffix(".json").write_text(json.dumps(js2, ensure_ascii=False), encoding="utf-8")
            out.append(dict(r, path=str(q), kind=f"tree_{side}_s"))
            stats[f"written {side}"] += 1
        (D / f"train_tree_{side}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    summary = {"design": "design/dialogue_test.md section 41.8 (ctx3s)", "src": str(W), "token_next": a.token_next, "stats": dict(stats), "tag_labels": dict(labels)}
    (D / "state_tags_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
