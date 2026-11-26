#!/usr/bin/env python3
"""Design 41.8: tag_metrics for any number of tag ids (ctx3s has three: me, other, next_me). Idempotent edit of
<finetune_dir>/finetune/loss.py after moshi_finetune_tag_frames.py: p_correct = the target tag's probability, p_other = the summed
probability of the other tag ids, p_sum = both. Marker: "ECE 6256 design 41.8: N tag ids".

  python -I pace/patches/moshi_finetune_tag3.py ~/scratch/ece6256/moshi-finetune
"""
import sys
from pathlib import Path

OLD = '''        if n == 0 or len(tag_ids) != 2:
            return float("nan"), float("nan"), float("nan"), 0
        lg = text_logits.reshape(-1, text_logits.size(-1))[m.reshape(-1)].float()
        p = torch.softmax(lg, dim=-1)
        t = tg.reshape(-1)[m.reshape(-1)]
        other = torch.where(t == tag_ids[0], torch.full_like(t, tag_ids[1]), torch.full_like(t, tag_ids[0]))
        pc = p.gather(1, t[:, None]).squeeze(1)
        po = p.gather(1, other[:, None]).squeeze(1)
        return pc.mean().item(), po.mean().item(), (pc + po).mean().item(), n
'''
NEW = '''        if n == 0 or len(tag_ids) < 2:
            return float("nan"), float("nan"), float("nan"), 0
        lg = text_logits.reshape(-1, text_logits.size(-1))[m.reshape(-1)].float()
        p = torch.softmax(lg, dim=-1)
        t = tg.reshape(-1)[m.reshape(-1)]
        pc = p.gather(1, t[:, None]).squeeze(1)
        ids = torch.tensor(list(tag_ids), device=p.device, dtype=t.dtype)
        p_tags = p[:, ids]                                   # ECE 6256 design 41.8: N tag ids; p_other = the other tags together
        po = p_tags.sum(1) - pc
        return pc.mean().item(), po.mean().item(), (pc + po).mean().item(), n
'''


def main():
    root = Path(sys.argv[1]).expanduser()
    f = root / "finetune" / "loss.py"
    s = f.read_text(encoding="utf-8")
    if "ECE 6256 design 41.8: N tag ids" in s:
        print("already applied"); return
    assert s.count(OLD) == 1, "the two-id tag_metrics block was not found (apply moshi_finetune_tag_frames.py first)"
    f.write_text(s.replace(OLD, NEW), encoding="utf-8")
    print("patched", f)


if __name__ == "__main__":
    main()
