# Judge panel: deepseek x 3, mimo x 3 on 238 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

14 clips dropped because a judge has no pass on them: int_near/112, int_near/113, int_near/115, int_near/116, int_near/117, int_near/118, int_near/119, int_near/120, int_near/121, int_near/122, int_near/123, int_near/124 ....
3 (judge, pass) labels missing; the judge's label for that clip is the majority of its other passes and the pass is left out of its agreement figures (Fleiss' kappa uses complete rows only): deepseek run 1 int_near/114, deepseek run 3 int_near/103, deepseek run 3 int_near/114.

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| deepseek | 3 | 79% | 0.67 | 0.67 | 88% | 0.77 | 6 |
| mimo | 3 | 81% | 0.70 | 0.70 | 92% | 0.83 | 9 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| deepseek vs mimo | 79% | 0.67 | 92% | 0.84 |

## The panel

Disputed (tie between judges on the four classes): 50 of 238; unstable within a judge: deepseek 6, mimo 9.

| task | n | Respond deepseek | Respond mimo | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|---|
| st_near_plain | 126 | 45% | 48% | 44% (22) | 44% (5) | 32 / 1 / 6 |
| int_near | 112 | 47% | 51% | 43% (28) | 43% (14) | 21 / 9 / 3 |

| Sep (points) | deepseek | mimo | panel | by vote |
|---|---|---|---|---|
| int_near − st_near_plain | +2 | +3 | -2 | -2 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 2); respond_share = share of the 6 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | judges split 1:1 on Respond vs rest | 19 | 8% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 25 | 11% |
| any | contested, or any pass of any judge differs from the others | 115 | 48% |
| agreed | every pass of every judge gives the same class | 123 | 52% |

Vote split: 2:0 219, 1:1 19. respond_share: 0.3 <= share <= 0.7 24, all passes agree (share 0 or 1) 173, share in (0, 0.3) or (0.7, 1) 41.
