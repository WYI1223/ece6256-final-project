# Judge panel: mimo x 3 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| mimo | 3 | 83% | 0.65 | 0.65 | 86% | 0.69 | 2 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|

## The panel

Disputed (tie between judges on the four classes): 0 of 252; unstable within a judge: mimo 2.

| task | n | Respond mimo | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|
| st_near_plain | 126 | 87% | 87% (0) | 87% (0) | 7 / 3 / 3 |
| int_near | 126 | 48% | 48% (0) | 48% (0) | 48 / 0 / 5 |

| Sep (points) | mimo | panel | by vote |
|---|---|---|---|
| int_near − st_near_plain | -39 | -39 | -39 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 1); respond_share = share of the 3 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | no even split possible (odd panel) | 0 | 0% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 52 | 21% |
| any | contested, or any pass of any judge differs from the others | 63 | 25% |
| agreed | every pass of every judge gives the same class | 189 | 75% |

Vote split: 1:0 252. respond_share: 0.3 <= share <= 0.7 52, all passes agree (share 0 or 1) 200.
