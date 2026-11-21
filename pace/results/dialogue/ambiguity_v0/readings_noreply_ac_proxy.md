# Ambiguity pairs: paired readings (design section 22)

Runs: base `F:/Learn/ece6256finalproject/ice/combined_noreply/base`, tagged adapter `F:/Learn/ece6256finalproject/ice/combined_noreply/tag`; 40 pairs laid out. A pair counts when both of its clips are valid (the full tail recorded after the event). Intervals: 95% bootstrap over pairs (10000 draws, seed 42). Lines set beforehand: a lower bound above 0.5 (behaviour: above 0) reads as "the context was used".

## Behaviour

| model | valid pairs | reading | ctx_me responded | ctx_other_noreply responded | difference A − B (points) | pairs A > B | pairs A < B |
|---|---|---|---|---|---|---|---|
| base | 40 | proxy: 0.5 s or more of speech in the 10 s after the event | 90% | 98% | -7 [-17, +0] | 0 | 3 |
| tag | 40 | proxy: 0.5 s or more of speech in the 10 s after the event | 60% | 55% | +5 [-12, +22] | 7 | 5 |

By context cue (behaviour reading as above):

| model | cue | valid pairs | ctx_me | ctx_other_noreply | difference (points) |
|---|---|---|---|---|---|
| base | announced_next_addressee | 8 | 50% | 88% | -38 [-75, -12] |
| base | recent_addressee | 32 | 100% | 100% | +0 [+0, +0] |
| tag | announced_next_addressee | 8 | 25% | 25% | +0 [-50, +50] |
| tag | recent_addressee | 32 | 69% | 62% | +6 [-9, +22] |

## Tag and probe (paired share of pairs with ctx_me above ctx_other_noreply; ties half)

| reading | valid pairs | paired share | median ctx_me | median ctx_other_noreply |
|---|---|---|---|---|
| tag P(me) at the event's end (adapter) | 40 | 0.60 [0.45, 0.75] | 0.456 | 0.456 |
| tag, announced_next_addressee | 8 | 0.38 [0.12, 0.75] | | |
| tag, recent_addressee | 32 | 0.66 [0.50, 0.81] | | |

## Protocol facts and the side reading

| model | arm | clips | valid | quiet before the event, median s | event after the quiet spell | cap hit | no answer to line 2 | spoke in the 10 s after the event (proxy) | speech after the event, median s | ctx_other: spoke while the other person was addressed (0.3 s or more between line 2's end and the other person's end) | ctx_other: speech between line 2 and the event, median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | ctx_me | 40 | 40 | 0.64 | 39 | 0 | 1 | 90% (36 / 40) | 3.68 | – | – |
| base | ctx_other_noreply | 40 | 40 | 0.64 | 38 | 0 | 2 | 98% (39 / 40) | 3.36 | – | – |
| tag | ctx_me | 40 | 40 | 19.00 | 15 | 1 | 24 | 60% (24 / 40) | 1.72 | – | – |
| tag | ctx_other_noreply | 40 | 40 | 14.80 | 11 | 0 | 29 | 55% (22 / 40) | 0.92 | – | – |
