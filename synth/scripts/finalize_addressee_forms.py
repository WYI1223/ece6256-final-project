#!/usr/bin/env python3
"""After the text annotators have read the re-worded leaves (apply_addressee_forms.py, then verify_context_trees.py):
a pair uses its new wording only if every annotator gives the built-for answer on both of its leaves; otherwise it goes back to the
wording of the source trees, which was screened in the same way (design 41.14).

  python -I synth/scripts/finalize_addressee_forms.py --trees synth/events/context_trees_v1_forms2.jsonl --out synth/events/context_trees_v1_forms2_final.jsonl
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WANT = {"me": "assistant", "other": "other"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", required=True)
    ap.add_argument("--source", default="synth/events/context_trees_v1_kept.jsonl")
    ap.add_argument("--judge", nargs="+", default=["deepseek", "mimo"])
    ap.add_argument("--dir", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in (REPO / a.trees).read_text(encoding="utf-8").splitlines() if l.strip()]
    meta, trees = rows[0]["_meta"], [t for t in rows if "leaves" in t]
    src = {t["id"]: t for t in (json.loads(l) for l in (REPO / a.source).read_text(encoding="utf-8").splitlines() if l.strip()) if "leaves" in t}
    d = REPO / (a.dir or "labeling/" + Path(a.trees).stem)
    ans = defaultdict(dict)
    for j in a.judge:
        for r in csv.DictReader(open(d / f"model_{j}.csv", encoding="utf-8-sig")):
            ans[(r["tree"], r["leaf"])][j] = r["answer"]
    n = Counter()
    by_form = defaultdict(lambda: [0, 0])
    leaf_ok = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    out = []
    for t in trees:
        use = {}
        for pair, leaves in t["pairs"].items():
            ok = True
            for leaf in leaves:
                for j in a.judge:
                    got = ans.get((t["id"], leaf), {}).get(j, "")
                    if not got:
                        raise SystemExit(f"no answer of {j} for {t['id']} {leaf}")
                    good = got == WANT[t["expect"][leaf]]
                    leaf_ok[leaf][j][0] += good
                    leaf_ok[leaf][j][1] += 1
                    ok &= good
            key = ("announce", t["forms2"]["announce"]) if pair == "note" else ("handoff", t["forms2"]["handoff"])
            by_form[key][0] += ok
            by_form[key][1] += 1
            n[(pair, "new" if ok else "old")] += 1
            use[pair] = "new" if ok else "old"
            if not ok:
                for leaf in leaves:
                    t["leaves"][leaf] = src[t["id"]]["leaves"][leaf]
        t["wording"] = use
        t["forms2"]["apply"] = [pair for pair in ("note", "handoff") if use.get(pair) == "new"]   # the pairs whose changed line is to be rendered and swapped in
        out.append(t)
    meta = dict(meta, version=meta["version"] + "_final", kept_by=a.judge, pairs={f"{p}_{w}": c for (p, w), c in sorted(n.items())},
                rule="a pair keeps its new wording only if every annotator gives the built-for answer on both leaves; otherwise both leaves carry the source wording")
    (REPO / a.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [{"_meta": meta}] + out) + "\n", encoding="utf-8", newline="\n")
    print({f"{p}_{w}": c for (p, w), c in sorted(n.items())})
    for leaf in sorted(leaf_ok):
        print(" ", leaf, {j: f"{k}/{m}" for j, (k, m) in leaf_ok[leaf].items()})
    print("  forms with fewer than half of their pairs passing:", sorted((k, f"{v[0]}/{v[1]}") for k, v in by_form.items() if v[0] * 2 < v[1]))
    print("  per form:", {f"{k[0][0]}{k[1]}": f"{v[0]}/{v[1]}" for k, v in sorted(by_form.items())})
    print("->", a.out)


if __name__ == "__main__":
    main()
