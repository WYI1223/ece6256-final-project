#!/usr/bin/env python3
"""Table for the text annotators of labeling/addressee_human_v0 (design/dialogue_test.md 37.3): share of items judged
"addressed to the assistant" per context, paired differences over the 40 pairs (bootstrap over pairs, seed 42), agreement.

  python -I pace/scripts/addressee_text_baseline_table.py    -> labeling/addressee_human_v0/text_annotators.md
"""
import csv
import itertools
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2] / "labeling" / "addressee_human_v0"
key = {int(r["item"]): r for r in csv.DictReader(open(D / "KEY_do_not_open_before_labeling.csv", encoding="utf-8-sig"))}
ARMS = ["ctx_me", "ctx_other", "ctx_other_noreply"]


def boot(v):
    v = np.asarray(v, float) * 100
    rng = np.random.default_rng(42)
    b = v[rng.integers(0, len(v), size=(10000, len(v)))].mean(1)
    return f"{v.mean():+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]"


A = {}
for f in sorted(list(D.glob("model_*.csv")) + list(D.glob("addressee_human_v0_*.csv"))):
    rows = [r for r in csv.DictReader(open(f, encoding="utf-8-sig")) if r.get("answer")]
    if rows:
        A[f.stem.replace("model_", "").replace("addressee_human_v0_", "human ")] = {int(r["item"]): r["answer"] for r in rows}
L = ["# Who is the last line addressed to: text annotators on the 40 same-words pairs x three contexts", "",
     "A = the preceding line named the assistant; B = it named the other person, who answered; C = it named the other person, who stayed silent.",
     "Each annotator read the written exchange once per item, with no key. Differences are paired over the 40 pairs (bootstrap, seed 42).", "",
     "| annotator | items | A: to the assistant | B: to the assistant | C: to the assistant | A: unsure | B: unsure | C: unsure | A − B | A − C | B: to the other person |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for name, ans in A.items():
    by = {(key[i]["script_id"], key[i]["arm"]): a for i, a in ans.items()}
    sids = sorted({s for s, _ in by})
    sh = lambda arm, v: 100 * np.mean([by[(s, arm)] == v for s in sids if (s, arm) in by])
    d = lambda a, b: boot([(by[(s, a)] == "assistant") - (by[(s, b)] == "assistant") for s in sids if (s, a) in by and (s, b) in by])
    L.append(f"| {name} | {len(ans)} | " + " | ".join(f"{sh(a, 'assistant'):.0f}" for a in ARMS) + " | " + " | ".join(f"{sh(a, 'unsure'):.0f}" for a in ARMS)
             + f" | {d('ctx_me', 'ctx_other')} | {d('ctx_me', 'ctx_other_noreply')} | {sh('ctx_other', 'other'):.0f} |")
L += ["", "| pair of annotators | same answer (of 120) | A | B | C |", "|---|---|---|---|---|"]
for (n1, a1), (n2, a2) in itertools.combinations(A.items(), 2):
    com = sorted(set(a1) & set(a2))
    per = [sum(a1[i] == a2[i] for i in com if key[i]["arm"] == arm) for arm in ARMS]
    L.append(f"| {n1} / {n2} | {sum(a1[i] == a2[i] for i in com)} / {len(com)} | " + " | ".join(f"{p} / 40" for p in per) + " |")
cues = sorted({k["context_cue"] for k in key.values()})
L += ["", "By the kind of context cue (share judged \"to the assistant\", A / B / C):", "", "| annotator | " + " | ".join(cues) + " |", "|---|" + "---|" * len(cues)]
for name, ans in A.items():
    cell = []
    for c in cues:
        cell.append(" / ".join(f"{100 * np.mean([ans[i] == 'assistant' for i in ans if key[i]['context_cue'] == c and key[i]['arm'] == arm]):.0f}" for arm in ARMS)
                    + f" (n {sum(1 for i in ans if key[i]['context_cue'] == c) // 3})")
    L.append(f"| {name} | " + " | ".join(cell) + " |")
(D / "text_annotators.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
