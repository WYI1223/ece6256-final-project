# Reference pass of lora_dlg_listen_tag_nall_s0 on the context-swapped pairs (design 31)

lp = sum over the text-stream frames [tag, tag + 25) of the log-probability of the target token; preferred = the context's own target, rejected = the other context's continuation (synth/scripts/build_ctx_pairs.py).

| variant | n pairs | mean lp(pos) | mean lp(neg) | mean lp(pos) − lp(neg) | median | share > 0 |
|---|---|---|---|---|---|---|
| ctx_me | 206 | -19.5 | -5.4 | -14.1 | -12.9 | 0.024 |
| ctx_other | 206 | -9.5 | -24.1 | +14.6 | +13.5 | 0.927 |
| ctx_other_noreply | 206 | -9.3 | -24.2 | +14.9 | +13.5 | 0.956 |
