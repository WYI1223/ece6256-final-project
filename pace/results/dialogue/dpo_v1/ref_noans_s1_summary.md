# Reference pass of lora_dlg_listen_tag_nall_s1 on the no-answer pairs (design 29.1)

lp = sum over the text-stream frames [tag, tag + 25) of the log-probability of the target token, tag = the frame where the preferred (answer) and rejected (silent) text streams first differ; the same pairs and measure as ref_noans_s0_summary.md.

| n pairs | mean lp(pos) | mean lp(neg) | mean lp(pos) − lp(neg) | median | share > 0 |
|---|---|---|---|---|---|
| 457 | -11.1 | -2.9 | -8.2 | -7.9 | 0.046 |
