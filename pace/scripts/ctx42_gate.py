"""42.1 signal gate over all rollout shards of one start (word-token reward), plus the split of the groups (all spoke / all silent / mixed)
by arm and kind, and the prefix flags (design/dialogue_test.md 42.8).
  python -I pace/scripts/ctx42_gate.py <dir whose subdirs each hold one extracted rollout tar (out/)>"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctx_branch_rollouts import spoke_words  # noqa: E402

root = Path(sys.argv[1])
c, ck, flags = collections.Counter(), collections.Counter(), collections.Counter()
n_clips = 0
for out in sorted(root.glob("*/out")):
    rows = [json.loads(l) for l in open(out / "rollouts.jsonl")]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["arm"], str(r["n"]))].append(r)
    for (arm, n), rs in g.items():
        cdir = out / arm / n
        z0 = np.load(cdir / "prefix.npz")
        vals = []
        for r in rs:
            tl = json.load(open(cdir / f"timeline_{r['k']}.json"))
            z1 = np.load(cdir / f"branch_{r['k']}.npz")
            vals.append(spoke_words(np.concatenate([z0["steps"], z1["steps"]]), np.concatenate([z0["tokens"], z1["tokens"]]), tl)[1])
        kind = "mixed" if 0 < sum(vals) < len(vals) else ("all_spoke" if sum(vals) == len(vals) else "all_silent")
        c[(arm, kind)] += 1
        ck[(rs[0]["tree_pair"], kind)] += 1
        for f in rs[0].get("flags") or []:
            if f.startswith("no_reply"):
                flags[f.split("_")[2] if f.startswith("no_reply_after") else f.split("_", 2)[2]] += 1
        n_clips += 1
mixed = sum(v for (a, k), v in c.items() if k == "mixed")
print(f"clips {n_clips}; mixed {mixed} ({100 * mixed / max(1, n_clips):.1f}%); gate 20% -> {'pass' if mixed / max(1, n_clips) >= 0.2 else 'FAIL'}")
print("by arm:", sorted(c.items()))
print("by kind:", sorted(ck.items()))
print("no-reply flags (line):", flags.most_common(8))
