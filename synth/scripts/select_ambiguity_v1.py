#!/usr/bin/env python3
"""Keep the candidate pairs on which the three text annotators agree (design/dialogue_test.md 37.6 and 38).

A pair is kept if DeepSeek flash, MiMo flash and Claude Sonnet all read the last line as addressed to the assistant in
context A and to the other person in context B. Everything else is dropped and listed. Both candidate batches are read.

  python -I synth/scripts/select_ambiguity_v1.py
  -> synth/events/ambiguity_v1_scripts.jsonl     the kept pairs (same fields as ambiguity_v0_scripts.jsonl); only written
                                                 when every batch has all three annotators
  -> labeling/addressee_v1/selection.md          counts, per-annotator shares, the dropped pairs with the three verdicts
"""
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PANEL = ["deepseek", "mimo", "claude_sonnet_agent"]
BATCHES = [("labeling/addressee_v1", "synth/events/ambiguity_v1_candidates.jsonl"), ("labeling/addressee_v1_b2", "synth/events/ambiguity_v1_candidates_b2.jsonl")]


def main():
    pairs, verdict, complete, meta0 = [], {}, True, None
    for d, cf in BATCHES:
        d, cf = REPO / d, REPO / cf
        if not cf.exists():
            continue
        cand = [json.loads(l) for l in open(cf, encoding="utf-8") if l.strip()]
        meta0 = meta0 or cand[0]["_meta"]
        key = {int(r["item"]): r for r in csv.DictReader(open(d / "KEY.csv", encoding="utf-8-sig"))}
        ans = {}
        for p in PANEL:
            f = d / f"model_{p}.csv"
            if f.exists():
                ans[p] = {(key[int(r["item"])]["pair"], key[int(r["item"])]["arm"]): r["answer"] for r in csv.DictReader(open(f, encoding="utf-8-sig")) if r.get("answer")}
            else:
                complete = False
                print("missing", d.name + "/" + f.name)
        for c in cand:
            if "id" in c:
                pairs.append(c)
                verdict[c["id"]] = {p: (ans[p].get((c["id"], "ctx_me"), "?"), ans[p].get((c["id"], "ctx_other"), "?")) for p in PANEL if p in ans}
    keep, drop = [], []
    for c in pairs:
        v = verdict[c["id"]]
        ok = len(v) == len(PANEL) and all(a == "assistant" and b == "other" for a, b in v.values())
        (keep if ok else drop).append(c)
    L = ["# Second version of the same-words pairs: which candidates the annotators agree on", "",
         "Annotators: " + ", ".join(PANEL) + ("" if complete else "  (**a batch is still missing an annotator; its pairs count as dropped for now**)") + ".", "",
         "| annotator | pairs judged | A: assistant | B: other | B: assistant | B: unsure |", "|---|---|---|---|---|---|"]
    for p in PANEL:
        vs = [verdict[c["id"]][p] for c in pairs if p in verdict[c["id"]]]
        if vs:
            L.append(f"| {p} | {len(vs)} | {100 * sum(a == 'assistant' for a, _ in vs) / len(vs):.0f} | {100 * sum(b == 'other' for _, b in vs) / len(vs):.0f} | "
                     f"{100 * sum(b == 'assistant' for _, b in vs) / len(vs):.0f} | {100 * sum(b == 'unsure' for _, b in vs) / len(vs):.0f} |")
    L += ["", "| kind | candidates | kept |", "|---|---|---|"]
    for k in sorted({c["context_cue"] for c in pairs}):
        L.append(f"| {k} | {sum(c['context_cue'] == k for c in pairs)} | {sum(c['context_cue'] == k for c in keep)} |")
    L.append(f"| all | {len(pairs)} | **{len(keep)}** |")
    head = len(L)
    L += ["", "Dropped pairs (verdicts in the order of the annotators; a = assistant, o = other, u = unsure, ? = not judged yet):", "", "| pair | kind | A | B | last line |", "|---|---|---|---|---|"]
    for c in drop:
        v = verdict[c["id"]]
        L.append(f"| {c['id']} | {c['context_cue']} | {''.join(v[p][0][0] if p in v else '?' for p in PANEL)} | {''.join(v[p][1][0] if p in v else '?' for p in PANEL)} | {c['lines']['ev_amb']} |")
    (REPO / "labeling/addressee_v1/selection.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    if complete:
        meta = dict(meta0)
        meta.update({"version": "ambiguity_v1_scripts", "n_pairs": len(keep), "n_candidates": len(pairs),
                     "kinds": {k: sum(c["context_cue"] == k for c in keep) for k in sorted({c["context_cue"] for c in keep})},
                     "arms": {"ctx_me": "context A: the last line is for the assistant", "ctx_other": "context B: the last line is for the other person"},
                     "filter": "kept only pairs on which deepseek-flash, mimo-v2.6-flash and Claude Sonnet all read A as addressed to the assistant and B as addressed to the other person (one pass each, text only)"})
        out = [{"_meta": meta}]
        for c in keep:
            c = dict(c)
            c["review_status"] = "hand_written_2026-11-25_three_text_annotators_agree"
            out.append(c)
        (REPO / "synth/events/ambiguity_v1_scripts.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L[:head]))
    print("dropped", len(drop), "| scripts file written:", complete)


if __name__ == "__main__":
    main()
