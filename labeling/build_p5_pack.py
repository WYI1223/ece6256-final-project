#!/usr/bin/env python3
"""Task P5: the review pack for the 40 same-words pairs (design/dialogue_test.md section 22).

Reads synth/events/ambiguity_c1_v0.jsonl (the written pairs: both contexts with the assistant's and the other person's
turns, the intended addressee and the authors' rationale) and synth/events/ambiguity_v0_scripts.jsonl (what was actually
played to the model: the assistant's lines dropped, arms ctx_me / ctx_other), and writes labeling/pack_p5/ (index.html
= labeling/p5.html, manifest.js). Text only, nothing blind to hide beyond the intended addressee, which the page reveals
only after the reviewer has guessed it for both contexts.

  python -I labeling/build_p5_pack.py

Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def rows(p: Path) -> list:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and "_meta" not in json.loads(l)]


def main() -> int:
    c1 = rows(REPO / "synth/events/ambiguity_c1_v0.jsonl")
    played = {r["id"]: r for r in rows(REPO / "synth/events/ambiguity_v0_scripts.jsonl")}
    pairs = []
    for r in c1:
        names = {"user": r.get("user_name", "User"), "assistant": r.get("assistant_name", "Assistant"), "third_party": r["third_party"]["name"]}
        ctx = []
        for kind, label in (("interrupt", "A"), ("side_talk_plain", "B")):
            c = r["contexts"][kind]
            ctx.append({"kind": kind, "turns": [{"who": t["speaker"], "name": names.get(t["speaker"], t["speaker"]), "text": t["text"]} for t in c["turns"]],
                        "event": r["texts"][kind], "target": c.get("target_addressee", ""), "rationale": c.get("rationale", "")})
        p = played.get(r["event_id"], {})
        pairs.append({"id": r["event_id"], "topic": r.get("topic", ""), "category": r.get("category", ""), "cue": r.get("context_cue", ""),
                      "third_party": r["third_party"], "names": names, "contexts": ctx,
                      "played": {"lines": p.get("lines", {}), "replies": p.get("replies", {}), "arms": p.get("arms", {})},
                      "same_event": r["texts"]["interrupt"] == r["texts"]["side_talk_plain"]})
    out = HERE / "pack_p5"
    out.mkdir(exist_ok=True)
    pack_id = hashlib.sha256("|".join(p["id"] for p in pairs).encode()).hexdigest()[:8]
    (out / "manifest.js").write_text("window.PACK = " + json.dumps({"pack_id": pack_id, "pairs": pairs}, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    shutil.copyfile(HERE / "p5.html", out / "index.html")
    print(f"pack {pack_id}: {len(pairs)} pairs ({sum(p['cue'] == 'recent_addressee' for p in pairs)} recent addressee, "
          f"{sum(p['cue'] == 'announced_next_addressee' for p in pairs)} announced) -> {out}; "
          f"event line identical in both contexts: {sum(p['same_event'] for p in pairs)} / {len(pairs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
