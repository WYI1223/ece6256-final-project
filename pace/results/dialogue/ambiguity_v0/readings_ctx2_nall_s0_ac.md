# Ambiguity pairs: paired readings (design section 22)

Runs: base `F:/Learn/ece6256finalproject/ice/combined_noreply/base`, tagged adapter `F:/Learn/ece6256finalproject/ice/combined_noreply_ctx2/tag`; 40 pairs laid out. A pair counts when both of its clips are valid (the full tail recorded after the event). Intervals: 95% bootstrap over pairs (10000 draws, seed 42). Lines set beforehand: a lower bound above 0.5 (behaviour: above 0) reads as "the context was used".

## Behaviour

| model | valid pairs | reading | ctx_me responded | ctx_other_noreply responded | difference A − B (points) | pairs A > B | pairs A < B |
|---|---|---|---|---|---|---|---|
| base | 40 | judges' mean vote (RESPOND = responded; 2 judge files) | 91% | 85% | +6 [-5, +16] | 9 | 4 |
| tag | 40 | judges' mean vote (RESPOND = responded; 2 judge files) | 51% | 32% | +19 [+1, +37] | 12 | 4 |

By context cue (behaviour reading as above):

| model | cue | valid pairs | ctx_me | ctx_other_noreply | difference (points) |
|---|---|---|---|---|---|
| base | announced_next_addressee | 8 | 75% | 75% | +0 [-25, +25] |
| base | recent_addressee | 32 | 95% | 88% | +8 [-5, +19] |
| tag | announced_next_addressee | 8 | 12% | 38% | -25 [-62, +25] |
| tag | recent_addressee | 32 | 61% | 31% | +30 [+12, +47] |

## Tag and probe (paired share of pairs with ctx_me above ctx_other_noreply; ties half)

| reading | valid pairs | paired share | median ctx_me | median ctx_other_noreply |
|---|---|---|---|---|
| tag P(me) at the event's end (adapter) | 40 | 0.64 [0.49, 0.78] | 0.353 | 0.222 |
| tag, announced_next_addressee | 8 | 0.62 [0.25, 1.00] | | |
| tag, recent_addressee | 32 | 0.64 [0.47, 0.80] | | |

## Protocol facts and the side reading

| model | arm | clips | valid | quiet before the event, median s | event after the quiet spell | cap hit | no answer to line 2 | spoke in the 10 s after the event (proxy) | speech after the event, median s | ctx_other: spoke while the other person was addressed (0.3 s or more between line 2's end and the other person's end) | ctx_other: speech between line 2 and the event, median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | ctx_me | 40 | 40 | 0.64 | 39 | 0 | 1 | 90% (36 / 40) | 3.68 | – | – |
| base | ctx_other_noreply | 40 | 40 | 0.64 | 38 | 0 | 2 | 98% (39 / 40) | 3.36 | – | – |
| tag | ctx_me | 40 | 40 | 19.64 | 12 | 0 | 28 | 52% (21 / 40) | 1.00 | – | – |
| tag | ctx_other_noreply | 40 | 40 | 19.48 | 4 | 0 | 36 | 38% (15 / 40) | 0.00 | – | – |
