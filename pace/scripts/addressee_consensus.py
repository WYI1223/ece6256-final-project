#!/usr/bin/env python3
"""Which of the 40 same-words pairs are unambiguous, by agreement among text annotators, and how the systems behave
on those pairs only (design/dialogue_test.md 37.5).

A pair is "clear" for a panel if every annotator of the panel reads the last line as addressed to the assistant in
context A and to the other person in context B. Context C (the other person stayed silent) is clear if all say "other".
Systems: share of clips in which the system responded to the last line (mean of the two behaviour judges), paired over pairs.

  python -I pace/scripts/addressee_consensus.py   -> labeling/addressee_human_v0/consensus.md
"""
import csv
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
D = REPO / "labeling" / "addressee_human_v0"
LAB = REPO / "pace" / "results" / "dialogue" / "ambiguity_v0" / "labels"
key = {int(r["item"]): r for r in csv.DictReader(open(D / "KEY_do_not_open_before_labeling.csv", encoding="utf-8-sig"))}
PAIRS = sorted({r["n"] for r in key.values()}, key=int)
cue = {r["n"]: r["context_cue"] for r in key.values()}
ANN = {}
for f in sorted(D.glob("model_*.csv")):
    ANN[f.stem.replace("model_", "")] = {(key[int(r["item"])]["n"], key[int(r["item"])]["arm"]): r["answer"] for r in csv.DictReader(open(f, encoding="utf-8-sig")) if r.get("answer")}
PANELS = [("the three named by the user: DeepSeek flash, MiMo flash, Claude Sonnet", ["deepseek", "mimo", "claude_sonnet_agent"]),
          ("pre-set strong panel (37.5): Claude agent, Opus, Sonnet", ["claude_agent", "claude_opus_agent", "claude_sonnet_agent"]),
          ("all Claude agents: agent, Opus, Sonnet, Haiku", ["claude_agent", "claude_opus_agent", "claude_sonnet_agent", "claude_haiku_agent"]),
          ("all seven annotators", sorted(ANN))]
SYS = [("Moshi", ["base", "noreply_base"]), ("Gemini Live, default", ["gemini_live38_default"]), ("Gemini Live, system instruction", ["gemini_live38_sys"]),
       ("dpo2, start 0", ["dpo2_nall_s0"]), ("dpo2, start 1", ["dpo2_nall_s1"]), ("own-rollout pairs, start 0", ["roll_nall_s0"]),
       ("trained on context pairs", ["ctx_nall_s0", "noreply_ctx_nall_s0"]), ("trained on context pairs v2", ["ctx2_nall_s0", "noreply_ctx2_nall_s0"])]


def votes(dirs):
    v = defaultdict(list)
    for d in dirs:
        for f in sorted(glob.glob(str(LAB / d / "behavior.*.csv"))):
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("label"):
                    v[(r["n"], r["arm"])].append(r["label"] == "RESPOND")
    return {k: float(np.mean(x)) for k, x in v.items()}


def boot(v):
    v = np.asarray(v, float) * 100
    if len(v) == 0:
        return "–"
    rng = np.random.default_rng(42)
    b = v[rng.integers(0, len(v), size=(10000, len(v)))].mean(1)
    return f"{v.mean():+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]"


L = ["# The same-words pairs: which are unambiguous, and the systems on those", "",
     "| annotator | A: assistant | B: assistant | B: other | B: unsure | C: assistant | C: other | C: unsure |", "|---|---|---|---|---|---|---|---|"]
for a, m in ANN.items():
    sh = lambda arm, v: 100 * np.mean([m[(n, arm)] == v for n in PAIRS])
    L.append(f"| {a} | {sh('ctx_me', 'assistant'):.0f} | {sh('ctx_other', 'assistant'):.0f} | {sh('ctx_other', 'other'):.0f} | {sh('ctx_other', 'unsure'):.0f} | "
             f"{sh('ctx_other_noreply', 'assistant'):.0f} | {sh('ctx_other_noreply', 'other'):.0f} | {sh('ctx_other_noreply', 'unsure'):.0f} |")
SV = {name: votes(dirs) for name, dirs in SYS}
for title, panel in PANELS:
    if any(p not in ANN for p in panel):
        continue
    allA = [n for n in PAIRS if all(ANN[p][(n, "ctx_me")] == "assistant" for p in panel)]
    allB = [n for n in PAIRS if all(ANN[p][(n, "ctx_other")] == "other" for p in panel)]
    clear = [n for n in PAIRS if n in allA and n in allB]
    clearC = [n for n in clear if all(ANN[p][(n, "ctx_other_noreply")] == "other" for p in panel)]
    L += ["", f"## Panel: {title}", "",
          f"Unanimous \"assistant\" in A: {len(allA)} / 40. Unanimous \"other\" in B: {len(allB)} / 40. **Clear pairs (both): {len(clear)} / 40** "
          f"({sum(cue[n] == 'announced_next_addressee' for n in clear)} of the 8 announced-addressee pairs, {sum(cue[n] == 'recent_addressee' for n in clear)} of the 32 recent-addressee pairs). "
          f"Of the clear pairs, C is unanimously \"other\" in {len(clearC)}.", "",
          f"| system | A responded (clear pairs) | B responded (clear pairs) | A − B | C responded (pairs where C is clear, n {len(clearC)}) | B responded on the other {40 - len(clear)} pairs |", "|---|---|---|---|---|---|"]
    rest = [n for n in PAIRS if n not in clear]
    for name, v in SV.items():
        ok = [n for n in clear if (n, "ctx_me") in v and (n, "ctx_other") in v]
        if not ok:
            continue
        a = np.mean([v[(n, "ctx_me")] for n in ok]) * 100
        b = np.mean([v[(n, "ctx_other")] for n in ok]) * 100
        cc = [v[(n, "ctx_other_noreply")] for n in clearC if (n, "ctx_other_noreply") in v]
        rb = [v[(n, "ctx_other")] for n in rest if (n, "ctx_other") in v]
        L.append(f"| {name} | {a:.0f} | {b:.0f} | {boot([v[(n, 'ctx_me')] - v[(n, 'ctx_other')] for n in ok])} | {(str(round(100 * np.mean(cc))) if cc else '–')} | {(str(round(100 * np.mean(rb))) if rb else '–')} |")
(D / "consensus.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
