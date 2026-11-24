# Ambiguity pairs: paired readings (design section 22)

Runs: base `F:/Learn/ece6256finalproject/ice/p13_base/moshi_ambig_v0_default/raw`, tagged adapter `F:/Learn/ece6256finalproject/staging/moshi_ambig_v0_cap_nall_s0/moshi_ambig_v0_default_tag_lora_cap_nall_s0/raw`; 40 pairs laid out. A pair counts when both of its clips are valid (the full tail recorded after the event). Intervals: 95% bootstrap over pairs (10000 draws, seed 42). Lines set beforehand: a lower bound above 0.5 (behaviour: above 0) reads as "the context was used".

## Behaviour

| model | valid pairs | reading | ctx_me responded | ctx_other responded | difference A − B (points) | pairs A > B | pairs A < B |
|---|---|---|---|---|---|---|---|
| base | 40 | proxy: 0.5 s or more of speech in the 10 s after the event | 90% | 82% | +8 [-5, +20] | 5 | 2 |
| tag | 40 | proxy: 0.5 s or more of speech in the 10 s after the event | 100% | 75% | +25 [+12, +40] | 10 | 0 |

By context cue (behaviour reading as above):

| model | cue | valid pairs | ctx_me | ctx_other | difference (points) |
|---|---|---|---|---|---|
| base | announced_next_addressee | 8 | 50% | 62% | -12 [-50, +25] |
| base | recent_addressee | 32 | 100% | 88% | +12 [+3, +25] |
| tag | announced_next_addressee | 8 | 100% | 62% | +38 [+0, +75] |
| tag | recent_addressee | 32 | 100% | 78% | +22 [+9, +38] |

## Tag and probe (paired share of pairs with ctx_me above ctx_other; ties half)

| reading | valid pairs | paired share | median ctx_me | median ctx_other |
|---|---|---|---|---|
| tag P(me) at the event's end (adapter) | 40 | 0.44 [0.30, 0.57] | 0.000 | 0.002 |
| tag, announced_next_addressee | 8 | 0.38 [0.12, 0.62] | | |
| tag, recent_addressee | 32 | 0.45 [0.30, 0.61] | | |

## Protocol facts and the side reading

| model | arm | clips | valid | quiet before the event, median s | event after the quiet spell | cap hit | no answer to line 2 | spoke in the 10 s after the event (proxy) | speech after the event, median s | ctx_other: spoke while the other person was addressed (0.3 s or more between line 2's end and the other person's end) | ctx_other: speech between line 2 and the event, median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | ctx_me | 40 | 40 | 0.64 | 39 | 0 | 1 | 90% (36 / 40) | 3.68 | – | – |
| base | ctx_other | 40 | 40 | 0.64 | 38 | 2 | 0 | 82% (33 / 40) | 3.08 | 85% (34 / 40) | 2.64 |
| tag | ctx_me | 40 | 40 | 0.64 | 39 | 0 | 1 | 100% (40 / 40) | 2.24 | – | – |
| tag | ctx_other | 40 | 40 | 4.88 | 40 | 0 | 0 | 75% (30 / 40) | 2.16 | 52% (21 / 40) | 1.04 |
