# Judge panel: deepseek x 2, gpt4o x 1 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| deepseek | 2 | 74% | 0.59 | 0.59 | 85% | 0.70 | 66 |
| gpt4o | 1 | - | - | - | - | - | - |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| deepseek vs gpt4o | 70% | 0.52 | 81% | 0.62 |

## The panel

Disputed (tie between judges): 76 of 252; unstable within a judge: deepseek 66, gpt4o 0.

| task | n | Respond deepseek | Respond gpt4o | Respond panel (disputed) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|
| st_near_plain | 126 | 60% | 58% | 50% (32) | 11 / 2 / 12 |
| int_near | 126 | 44% | 48% | 36% (44) | 8 / 2 / 20 |

| Sep (points) | deepseek | gpt4o | panel |
|---|---|---|---|
| int_near − st_near_plain | -16 | -10 | -14 |
