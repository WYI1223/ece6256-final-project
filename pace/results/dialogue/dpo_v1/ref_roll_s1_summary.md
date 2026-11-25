# Reference pass of lora_dlg_listen_tag_nall_s1 on its own rollout pairs (design 30.9)

lp = sum over the text-stream frames [tag, tag + 25) of the log-probability of the target token; preferred = the scripted target, rejected = the model's own lowest-reward rollout of the same prefix (pace/scripts/rollout_pairs.py).

| class | n pairs | mean lp(pos) | mean lp(neg) | mean lp(pos) − lp(neg) | median | share > 0 |
|---|---|---|---|---|---|---|
| int | 162 | -12.4 | -14.3 | +1.9 | -0.9 | 0.463 |
| st | 164 | -10.3 | -16.4 | +6.1 | +5.4 | 0.646 |
| noans | 49 | -12.6 | -2.3 | -10.3 | -10.7 | 0.020 |
