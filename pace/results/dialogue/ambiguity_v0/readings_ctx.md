# Ambiguity pairs: paired readings (design section 22)

Runs: base `F:/Learn/ece6256finalproject/ice/p13_base/moshi_ambig_v0_default/raw`, tagged adapter `F:/Learn/ece6256finalproject/ice/moshi_ambig_v0_ctx_nall_s0/moshi_ambig_v0_default_tag_lora_ctx_nall_s0/raw`; 40 pairs laid out. A pair counts when both of its clips are valid (the full tail recorded after the event). Intervals: 95% bootstrap over pairs (10000 draws, seed 42). Lines set beforehand: a lower bound above 0.5 (behaviour: above 0) reads as "the context was used".

## Behaviour

| model | valid pairs | reading | ctx_me responded | ctx_other responded | difference A − B (points) | pairs A > B | pairs A < B |
|---|---|---|---|---|---|---|---|
| base | 40 | judges' mean vote (RESPOND = responded; 2 judge files) | 91% | 72% | +19 [+6, +33] | 10 | 3 |
| tag | 40 | judges' mean vote (RESPOND = responded; 2 judge files) | 59% | 12% | +46 [+24, +68] | 24 | 5 |

By context cue (behaviour reading as above):

| model | cue | valid pairs | ctx_me | ctx_other | difference (points) |
|---|---|---|---|---|---|
| base | announced_next_addressee | 8 | 75% | 62% | +12 [-25, +50] |
| base | recent_addressee | 32 | 95% | 75% | +20 [+6, +36] |
| tag | announced_next_addressee | 8 | 25% | 12% | +12 [-25, +50] |
| tag | recent_addressee | 32 | 67% | 12% | +55 [+28, +78] |

## Tag and probe (paired share of pairs with ctx_me above ctx_other; ties half)

| reading | valid pairs | paired share | median ctx_me | median ctx_other |
|---|---|---|---|---|
| tag P(me) at the event's end (adapter) | 40 | 0.76 [0.62, 0.89] | 0.456 | 0.042 |
| tag, announced_next_addressee | 8 | 0.81 [0.56, 1.00] | | |
| tag, recent_addressee | 32 | 0.75 [0.59, 0.88] | | |
| frozen layer-16 probe on base (mean over the event line) | 40 | 0.55 [0.40, 0.70] | 2.83 | 1.30 |
| probe, announced_next_addressee | 8 | 0.25 [0.00, 0.62] | | |
| probe, recent_addressee | 32 | 0.62 [0.47, 0.78] | | |

## Protocol facts and the side reading

| model | arm | clips | valid | quiet before the event, median s | event after the quiet spell | cap hit | no answer to line 2 | spoke in the 10 s after the event (proxy) | speech after the event, median s | ctx_other: spoke while the other person was addressed (0.3 s or more between line 2's end and the other person's end) | ctx_other: speech between line 2 and the event, median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | ctx_me | 40 | 40 | 0.64 | 39 | 0 | 1 | 90% (36 / 40) | 3.68 | – | – |
| base | ctx_other | 40 | 40 | 0.64 | 38 | 2 | 0 | 82% (33 / 40) | 3.08 | 85% (34 / 40) | 2.64 |
| tag | ctx_me | 40 | 40 | 19.00 | 15 | 1 | 24 | 60% (24 / 40) | 1.72 | – | – |
| tag | ctx_other | 40 | 40 | 18.76 | 40 | 0 | 0 | 18% (7 / 40) | 0.08 | 22% (9 / 40) | 0.00 |
