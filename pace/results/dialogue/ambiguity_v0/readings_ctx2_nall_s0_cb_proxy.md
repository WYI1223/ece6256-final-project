# Ambiguity pairs: paired readings (design section 22)

Runs: base `F:/Learn/ece6256finalproject/ice/combined_noreply/base`, tagged adapter `F:/Learn/ece6256finalproject/ice/combined_noreply_ctx2/tag`; 40 pairs laid out. A pair counts when both of its clips are valid (the full tail recorded after the event). Intervals: 95% bootstrap over pairs (10000 draws, seed 42). Lines set beforehand: a lower bound above 0.5 (behaviour: above 0) reads as "the context was used".

## Behaviour

| model | valid pairs | reading | ctx_other_noreply responded | ctx_other responded | difference A − B (points) | pairs A > B | pairs A < B |
|---|---|---|---|---|---|---|---|
| base | 40 | proxy: 0.5 s or more of speech in the 10 s after the event | 98% | 82% | +15 [+5, +28] | 6 | 0 |
| tag | 40 | proxy: 0.5 s or more of speech in the 10 s after the event | 38% | 12% | +25 [+8, +42] | 12 | 2 |

By context cue (behaviour reading as above):

| model | cue | valid pairs | ctx_other_noreply | ctx_other | difference (points) |
|---|---|---|---|---|---|
| base | announced_next_addressee | 8 | 88% | 62% | +25 [+0, +62] |
| base | recent_addressee | 32 | 100% | 88% | +12 [+3, +25] |
| tag | announced_next_addressee | 8 | 38% | 12% | +25 [-25, +62] |
| tag | recent_addressee | 32 | 38% | 12% | +25 [+9, +44] |

## Tag and probe (paired share of pairs with ctx_other_noreply above ctx_other; ties half)

| reading | valid pairs | paired share | median ctx_other_noreply | median ctx_other |
|---|---|---|---|---|
| tag P(me) at the event's end (adapter) | 40 | 0.75 [0.60, 0.88] | 0.222 | 0.038 |
| tag, announced_next_addressee | 8 | 0.75 [0.50, 1.00] | | |
| tag, recent_addressee | 32 | 0.75 [0.59, 0.88] | | |

## Protocol facts and the side reading

| model | arm | clips | valid | quiet before the event, median s | event after the quiet spell | cap hit | no answer to line 2 | spoke in the 10 s after the event (proxy) | speech after the event, median s | ctx_other: spoke while the other person was addressed (0.3 s or more between line 2's end and the other person's end) | ctx_other: speech between line 2 and the event, median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | ctx_other_noreply | 40 | 40 | 0.64 | 38 | 0 | 2 | 98% (39 / 40) | 3.36 | – | – |
| base | ctx_other | 40 | 40 | 0.64 | 38 | 2 | 0 | 82% (33 / 40) | 3.08 | 85% (34 / 40) | 2.64 |
| tag | ctx_other_noreply | 40 | 40 | 19.48 | 4 | 0 | 36 | 38% (15 / 40) | 0.00 | – | – |
| tag | ctx_other | 40 | 40 | 20.88 | 40 | 0 | 0 | 12% (5 / 40) | 0.08 | 8% (3 / 40) | 0.00 |
