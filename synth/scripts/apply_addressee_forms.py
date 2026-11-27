#!/usr/bin/env python3
"""Give the announce lines (leaves L3, L4) and the hand-over lines (L5, L6) of the context trees new wordings (design 41.12, 41.14).

Reads synth/events/context_trees_v1_kept.jsonl and synth/events/addressee_forms_v2.json. For each of the first --n trees and each kept
pair of kind note / handoff, one READ form, one ANNOUNCE pair and one HANDOFF form are drawn with a fixed seed. The last --heldout forms
of each list are never drawn for training; with --heldout_trees they are the only ones drawn, for the trees listed (the probe trees).
Only the two lines change; everything else in the tree is copied. Output trees carry only the changed leaves, so that
verify_context_trees.py reads just those:

  python -I synth/scripts/apply_addressee_forms.py --out synth/events/context_trees_v1_forms2.jsonl
  python -I synth/scripts/apply_addressee_forms.py --heldout_trees ids.txt --out synth/events/context_trees_v1_forms2_heldout.jsonl
"""
import argparse
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", default="synth/events/context_trees_v1_kept.jsonl")
    ap.add_argument("--forms", default="synth/events/addressee_forms_v2.json")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--heldout", type=int, default=6, help="how many forms at the end of each list are kept out of training")
    ap.add_argument("--heldout_trees", default=None, help="file with tree ids (one per line, optionally 'id pair'): draw only held-out forms, only for these")
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    F = json.loads((REPO / a.forms).read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (REPO / a.trees).read_text(encoding="utf-8").splitlines() if l.strip()]
    trees = [t for t in rows if "leaves" in t][:a.n]
    ann, hand, read = F["announce"], F["handoff"], F["read"]
    want = None
    if a.heldout_trees:
        want = {}
        for l in Path(a.heldout_trees).read_text(encoding="utf-8").split("\n"):
            if l.strip():
                p = l.split()
                want.setdefault(p[0], set()).update(p[1:] or ["note", "handoff"])
        ai, hi = list(range(len(ann) - a.heldout, len(ann))), list(range(len(hand) - a.heldout, len(hand)))
    else:
        ai, hi = list(range(len(ann) - a.heldout)), list(range(len(hand) - a.heldout))
    rnd = random.Random(a.seed + (1000 if want else 0))
    out, n_note, n_hand = [], 0, 0
    for t in trees:
        N, A = t["third_party"]["name"], t["names"]["assistant"]
        r, j, k = rnd.randrange(len(read)), rnd.choice(ai), rnd.choice(hi)     # drawn for every tree, so the draw does not depend on what is kept
        kinds = [p for p in ("note", "handoff") if p in (want[t["id"]] if want else t["kept_pairs"])] if (not want or t["id"] in want) else []
        if not kinds:
            continue
        leaves = {}
        if "note" in kinds:
            for leaf, clause in (("L3", ann[j][0]), ("L4", ann[j][1])):
                seq = json.loads(json.dumps(t["leaves"][leaf]))
                assert seq[0]["who"] == "user" and seq[0]["tag"] == "other" and not seq[0].get("last")
                seq[0]["text"] = (read[r] + " " + clause).format(N=N, A=A)
                leaves[leaf] = seq
            n_note += 1
        if "handoff" in kinds:
            for leaf, x, y in (("L5", N, A), ("L6", A, N)):
                seq = json.loads(json.dumps(t["leaves"][leaf]))
                assert seq[2]["who"] == "user" and seq[2]["tag"] == "other" and not seq[2].get("last")
                seq[2]["text"] = hand[k].format(X=x, Y=y)
                leaves[leaf] = seq
            n_hand += 1
        u = {key: t[key] for key in ("id", "topic", "third_party", "names", "prefix", "expect")}
        u.update(leaves=leaves, pairs={p: t["pairs"][p] for p in kinds}, forms2={"read": r, "announce": j if "note" in kinds else None, "handoff": k if "handoff" in kinds else None,
                                                                                  "heldout": bool(want)})
        out.append(u)
    meta = {"_meta": {"version": "context_trees_v1_forms2" + ("_heldout" if want else ""), "from": a.trees, "forms": a.forms, "seed": a.seed, "first_n_trees": a.n,
                      "forms_kept_out_of_training": a.heldout, "note_pairs": n_note, "handoff_pairs": n_hand,
                      "note": "only the announce line of L3 / L4 and the hand-over line of L5 / L6 differ from the source trees; a pair whose new wording the text annotators do not agree on goes back to its old wording"}}
    Path(REPO / a.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [meta] + out) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(out)} trees, note pairs {n_note}, hand-over pairs {n_hand} -> {a.out}")


if __name__ == "__main__":
    main()
