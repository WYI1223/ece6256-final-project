# Reference log-probabilities of the start on the no-answer pairs (design section 28.2, before training)

Adapter `lora_dlg_listen_tag_nall_s0` (job 7209023, restored from the archive); reference pass job 7270027 (the loader drops the last partial batch of four, so this table has 456 of 457 pairs; the missing pair `v2_p506` was added by job 7270769 to the merged training table `dpo_ref_nall_s0_all.json`). lp = sum over the 25 text-stream frames from the first frame where the preferred and the rejected text streams differ (the end-of-padding marker before the first answer word) of the log-probability of the target token; preferred = the clean pass's own answer, rejected = padding (silence) to the end.

| n pairs | mean lp(pos) | mean lp(neg) | mean lp(pos) − lp(neg) | median | share > 0 |
|---|---|---|---|---|---|
| 456 | -11.1 | -2.8 | -8.3 | -8.0 | 0.044 |

Reading: on these 25 frames the start model gives the silent continuation a higher log-probability than its own answer in all but 4% of the pairs (an answer is many tokens, padding is one repeated token); the preference term works on the change of this gap relative to the start, not on its sign.
