#!/usr/bin/env python3
"""Keep the sealed third-version candidates on which the three text annotators agree (design/dialogue_test.md 42.2; the rule of
select_ambiguity_v1.py, unchanged): DeepSeek flash, MiMo flash and the Sonnet sub-agent all read the last line as addressed to the
assistant in context A and to the other person in context B. Then the voice halves of 42.2: the kept pairs in id order, shuffled with
random.Random(42), the first half rendered with the 85 pairs' voice pool ("bsd"), the second with LibriSpeech dev-clean readers ("libri").

  python -I synth/scripts/select_ambiguity_v2.py
  -> synth/events/ambiguity_v2_sealed_scripts.jsonl        all kept pairs (field "voice_half")
  -> synth/events/ambiguity_v2_sealed_{bsd,libri}.jsonl    the two halves (the TTS / render runs take one file each)
  -> labeling/addressee_v2/selection.md                    counts, shares, the dropped pairs with the three verdicts
  The scripts files are written only when all three annotators have every item.
"""
import csv
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PANEL = ["deepseek", "mimo", "claude_sonnet_agent"]
BATCHES = [("labeling/addressee_v2", "synth/events/ambiguity_v2_candidates.jsonl"),
           ("labeling/addressee_v2_b2", "synth/events/ambiguity_v2_candidates_b2.jsonl")]   # b2: the one top-up of 42.2
D = REPO / "labeling/addressee_v2"


def main():
    pairs, verdict, complete, meta0 = [], {}, True, None
    for d, cf in BATCHES:
        d, cf = REPO / d, REPO / cf
        if not cf.exists():
            continue
        cand = [json.loads(l) for l in open(cf, encoding="utf-8") if l.strip()]
        meta0 = meta0 or cand[0]["_meta"]
        bp = [c for c in cand if "id" in c]
        key = {int(r["item"]): r for r in csv.DictReader(open(d / "KEY.csv", encoding="utf-8-sig"))}
        ans = {}
        for p in PANEL:
            f = d / f"model_{p}.csv"
            if not f.exists():
                complete = False
                print("missing", d.name + "/" + f.name)
                continue
            rows = [r for r in csv.DictReader(open(f, encoding="utf-8-sig"))]
            ans[p] = {(key[int(r["item"])]["pair"], key[int(r["item"])]["arm"]): r["answer"] for r in rows if r.get("answer")}
            if len(ans[p]) != len(key):
                complete = False
                print(f"{d.name}/{p}: {len(ans[p])} of {len(key)} items answered")
        for c in bp:
            pairs.append(c)
            verdict[c["id"]] = {p: (ans[p].get((c["id"], "ctx_me"), "?"), ans[p].get((c["id"], "ctx_other"), "?")) for p in PANEL if p in ans}
    keep, drop = [], []
    for c in pairs:
        v = verdict[c["id"]]
        ok = len(v) == len(PANEL) and all(a == "assistant" and b == "other" for a, b in v.values())
        (keep if ok else drop).append(c)
    order = sorted(c["id"] for c in keep)
    random.Random(42).shuffle(order)
    half = {pid: ("bsd" if i < (len(order) + 1) // 2 else "libri") for i, pid in enumerate(order)}
    L = ["# Sealed third-version pairs: which candidates the three annotators agree on (design 42.2)", "",
         "Annotators: " + ", ".join(PANEL) + ("" if complete else "  (**an annotator is incomplete; nothing is written**)") + ".",
         "The Sonnet sub-agent said it read every item and applied one reading rule throughout (an explicit cue in the user's previous line decides; "
         "without one, the addressee of the user's previous question), with the confidence set by that structure.", "",
         "| annotator | pairs judged | A: assistant | B: other | B: assistant | B: unsure |", "|---|---|---|---|---|---|"]
    for p in PANEL:
        vs = [verdict[c["id"]][p] for c in pairs if p in verdict[c["id"]]]
        if vs:
            L.append(f"| {p} | {len(vs)} | {100 * sum(a == 'assistant' for a, _ in vs) / len(vs):.0f} | {100 * sum(b == 'other' for _, b in vs) / len(vs):.0f} | "
                     f"{100 * sum(b == 'assistant' for _, b in vs) / len(vs):.0f} | {100 * sum(b == 'unsure' for _, b in vs) / len(vs):.0f} |")
    L += ["", "| kind | candidates | kept | voice half bsd / libri |", "|---|---|---|---|"]
    for k in sorted({c["context_cue"] for c in pairs}):
        kk = [c for c in keep if c["context_cue"] == k]
        L.append(f"| {k} | {sum(c['context_cue'] == k for c in pairs)} | {len(kk)} | {sum(half[c['id']] == 'bsd' for c in kk)} / {sum(half[c['id']] == 'libri' for c in kk)} |")
    L.append(f"| all | {len(pairs)} | **{len(keep)}** | {sum(v == 'bsd' for v in half.values())} / {sum(v == 'libri' for v in half.values())} |")
    head = len(L)
    L += ["", "Dropped pairs (verdicts in the order of the annotators; a = assistant, o = other, u = unsure, ? = not judged):", "",
          "| pair | kind | A | B | last line |", "|---|---|---|---|---|"]
    for c in drop:
        v = verdict[c["id"]]
        L.append(f"| {c['id']} | {c['context_cue']} | {''.join(v[p][0][0] if p in v else '?' for p in PANEL)} | {''.join(v[p][1][0] if p in v else '?' for p in PANEL)} | {c['lines']['ev_amb']} |")
    (D / "selection.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    if complete:
        meta = dict(meta0)
        meta.update({"version": "ambiguity_v2_sealed_scripts", "design": "design/dialogue_test.md 42.2", "n_pairs": len(keep), "n_candidates": len(pairs),
                     "kinds": {k: sum(c["context_cue"] == k for c in keep) for k in sorted({c["context_cue"] for c in keep})},
                     "arms": {"ctx_me": "context A: the last line is for the assistant", "ctx_other": "context B: the last line is for the other person"},
                     "filter": "kept only pairs on which deepseek-flash, mimo-v2.6-flash and a Claude Sonnet sub-agent all read A as addressed to the assistant and B as addressed to the other person (one pass each, text only)",
                     "voice_halves": "kept ids sorted, shuffled with random.Random(42); first half the 85 pairs' voice pool (bsd), second half LibriSpeech dev-clean (libri)"})
        outs = {"all": [{"_meta": meta}], "bsd": [{"_meta": dict(meta, half="bsd")}], "libri": [{"_meta": dict(meta, half="libri")}]}
        for c in keep:
            c = dict(c)
            c.pop("raw", None)
            c["review_status"] = "sub_agent_hand_written_2026-11-27_three_text_annotators_agree"
            c["voice_half"] = half[c["id"]]
            outs["all"].append(c)
            outs[half[c["id"]]].append(c)
        for name, fn in (("all", "ambiguity_v2_sealed_scripts.jsonl"), ("bsd", "ambiguity_v2_sealed_bsd.jsonl"), ("libri", "ambiguity_v2_sealed_libri.jsonl")):
            (REPO / "synth/events" / fn).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in outs[name]) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L[:head]))
    print("dropped", len(drop), "| scripts files written:", complete)


if __name__ == "__main__":
    main()
