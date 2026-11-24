# Reference pass of lora_dlg_listen_tag_nall_s0 on the decline pairs (design 32.1)

lp = sum over the text-stream frames [tag, tag + 25) of the log-probability of the target token; preferred = tag other + 2 s quiet (then the sentence, outside the window), rejected = the original listen target (tag other + the answer at once).

| n pairs | mean lp(pos) | mean lp(neg) | mean lp(pos) − lp(neg) | median | share > 0 |
|---|---|---|---|---|---|
| 228 | -7.8 | -9.6 | +1.8 | +1.4 | 0.596 |
