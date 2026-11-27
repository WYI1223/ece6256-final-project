#!/usr/bin/env python3
"""Design 42b.1: a sample whose json has "frame_w" [[first_frame, end_frame, weight], ...] (pace/scripts/ctx42b_samples.py) gets exactly
those per-frame loss weights (text and audio; frames not listed weigh 0) in place of the event-window weights of
moshi_finetune_frame_weights.py. The tag weight still multiplies on top (loss.py). Every other sample is unchanged. Applied after
pace/patches/moshi_finetune_own_text.py (anchors on the PG data-path line, so the block runs after the own_text one); idempotent.

  python3 pace/patches/moshi_finetune_frame_w.py ~/scratch/ece6256/moshi-finetune
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
MARK = "ECE 6256 design 42b: frame_w"
ANCHOR = "            pg = data.get(\"pg\")  # ECE 6256 PG (pace/patches/moshi_finetune_pg.py): a rollout sample\n"
NEW = (
    "            fws = data.get(\"frame_w\")  # " + MARK + " (pace/patches/moshi_finetune_frame_w.py): explicit per-frame weights\n"
    "            if fws:\n"
    "                f0w = int(round(start_sec * self.mimi.frame_rate))\n"
    "                fwt = torch.zeros(self.num_audio_frames)\n"
    "                for a_w, b_w, w_w in fws:\n"
    "                    a2, b2 = max(0, int(a_w) - f0w), min(self.num_audio_frames, int(b_w) - f0w)\n"
    "                    if b2 > a2:\n"
    "                        fwt[a2:b2] = float(w_w)\n"
    "                frame_weights = fwt\n"
    "                if getattr(self, \"_fww_logged\", 0) < 3:\n"
    "                    self._fww_logged = getattr(self, \"_fww_logged\", 0) + 1\n"
    "                    print(f\"frame_w: {len(fws)} weighted spans, {int((fwt > 0).sum())} of {self.num_audio_frames} frames > 0 in {path}\", flush=True)\n"
)
f = root / "finetune" / "data" / "interleaver.py"
s = f.read_text(encoding="utf-8")
if MARK in s:
    print("already applied")
    sys.exit(0)
assert "ECE 6256 design 42: own_text" in s, "apply moshi_finetune_own_text.py first"
assert s.count(ANCHOR) == 1, "the pg data-path line was not found"
s = s.replace(ANCHOR, NEW + ANCHOR)
f.write_text(s, encoding="utf-8")
print("patched", f)
