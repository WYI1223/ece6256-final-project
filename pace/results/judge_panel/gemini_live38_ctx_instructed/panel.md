# Judge panel: gpt4o x 1, mimo x 3 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| gpt4o | 1 | - | - | - | - | - | - |
| mimo | 3 | 77% | 0.62 | 0.62 | 88% | 0.73 | 4 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| gpt4o vs mimo | 69% | 0.49 | 87% | 0.71 |

## The panel

Disputed (tie between judges on the four classes): 77 of 252; unstable within a judge: gpt4o 0, mimo 4.
Agreement with gpt4o.1: panel 100% 4-class / 100% binary on the 175 undisputed clips; gpt4o 100% / 100%; mimo 69% / 87%.

| task | n | Respond gpt4o | Respond mimo | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|---|
| st_near_plain | 126 | 13% | 12% | 11% (32) | 11% (3) | 58 / 0 / 6 |
| int_near | 126 | 56% | 51% | 42% (45) | 42% (29) | 21 / 1 / 1 |

| Sep (points) | gpt4o | mimo | panel | by vote |
|---|---|---|---|---|
| int_near − st_near_plain | +44 | +39 | +31 | +31 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 2); respond_share = share of the 4 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | judges split 1:1 on Respond vs rest | 32 | 13% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 32 | 13% |
| any | contested, or any pass of any judge differs from the others | 120 | 48% |
| agreed | every pass of every judge gives the same class | 132 | 52% |

Vote split: 2:0 220, 1:1 32. respond_share: 0.3 <= share <= 0.7 14, all passes agree (share 0 or 1) 191, share in (0, 0.3) or (0.7, 1) 47.
