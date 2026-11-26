# Design 40.9 check: the mc_keep and reply-wait pairs by event tier

Reference tables of the pairs' two sides, regrouped by tier (`pace/scripts/dpo_ref_by_tier.py`; pair lists in `mc_lists/`). (a) the training start listen_tag_nall_s0 (tables of the 40.6 reference passes 7339573 / 7339574); (b) the trained mc_full checkpoint (reference pass on the same pairs, added when run).

## (a) listen_tag_nall_s0 (before training)

**mc_keep (early / mid: keep talking preferred, listen rejected; late: quiet preferred, respond rejected)**: 468 pairs matched, 0 not in the table

| tier | n | mean lp_pos - lp_neg | median | share preferred > 0 |
|---|---|---|---|---|
| early | 132 | -8.5 | -9.7 | 0.242 |
| mid | 114 | -1.9 | -1.6 | 0.412 |
| late | 222 | +30.1 | +30.4 | 1.000 |
| all | 468 | +11.4 | +11.4 | 0.643 |

**mc_st reply-wait (wait for the reply preferred, tag me + response rejected)**: 309 pairs matched, 0 not in the table

| tier | n | mean lp_pos - lp_neg | median | share preferred > 0 |
|---|---|---|---|---|
| early | 86 | +29.9 | +29.2 | 1.000 |
| mid | 75 | +27.7 | +25.6 | 1.000 |
| late | 148 | +31.7 | +30.3 | 1.000 |
| all | 309 | +30.2 | +28.5 | 1.000 |
