#!/usr/bin/env python3
"""Design 42.1: a sample whose json has "own_text" {"from": <content frame>, "tokens": [...]} (pace/scripts/ctx_branch_pairs.py) gets
those tokens written into its text stream from that frame on, in place of the stream the Interleaver rebuilds from the word alignments.
So the trainer sees exactly the text tokens the model sampled in its own rollout (its PAD / EPAD placement, its own tags), for the
preferred and the rejected sample of a pair alike (the DPO loader tokenizes both through this path). Frame weights, the DPO window and
the stock loss are untouched. Applied on top of pace/patches/moshi_finetune_pg.py (anchors on its data-path line); idempotent.

  python3 pace/patches/moshi_finetune_own_text.py ~/scratch/ece6256/moshi-finetune
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
MARK = "ECE 6256 design 42: own_text"
ANCHOR = "            pg = data.get(\"pg\")  # ECE 6256 PG (pace/patches/moshi_finetune_pg.py): a rollout sample\n"
NEW = (
    "            own = data.get(\"own_text\")  # " + MARK + " (pace/patches/moshi_finetune_own_text.py): the model's own sampled text stream\n"
    "            if own:\n"
    "                o0 = int(own.get(\"from\", 0)) - int(round(start_sec * self.mimi.frame_rate))\n"
    "                otoks = [int(t) for t in own[\"tokens\"]]\n"
    "                if o0 < 0:\n"
    "                    otoks, o0 = otoks[-o0:], 0\n"
    "                on = max(0, min(len(otoks), self.num_audio_frames - o0))\n"
    "                if on > 0:\n"
    "                    codes[0, 0, o0:o0 + on] = torch.tensor(otoks[:on], dtype=codes.dtype)\n"
    "                if getattr(self, \"_own_logged\", 0) < 3:\n"
    "                    self._own_logged = getattr(self, \"_own_logged\", 0) + 1\n"
    "                    print(f\"own_text: {on} sampled text frames from {o0} written into the stream of {path}\", flush=True)\n"
)

f = root / "finetune" / "data" / "interleaver.py"
s = f.read_text(encoding="utf-8")
if MARK in s:
    print("already applied")
    sys.exit(0)
assert s.count(ANCHOR) == 1, "the pg data-path line was not found (apply moshi_finetune_pg.py first)"
s = s.replace(ANCHOR, NEW + ANCHOR)
f.write_text(s, encoding="utf-8")
print("patched", f)
