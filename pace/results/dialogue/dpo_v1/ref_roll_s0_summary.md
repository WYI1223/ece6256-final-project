# Reference pass of lora_dlg_listen_tag_nall_s0 on the rollout pairs (design 30.5)

lp = sum over the text-stream frames [tag, tag + 25) of the log-probability of the target token; preferred = the scripted target, rejected = the model's own lowest-reward rollout of the same prefix (pace/scripts/rollout_pairs.py).

| class | n pairs | mean lp(pos) | mean lp(neg) | mean lp(pos) − lp(neg) | median | share > 0 |
|---|---|---|---|---|---|---|
| int | 180 | -12.5 | -13.3 | +0.8 | -1.1 | 0.450 |
| st | 190 | -10.2 | -14.8 | +4.6 | +2.5 | 0.632 |
| noans | 42 | -12.2 | -1.6 | -10.5 | -10.7 | 0.000 |
