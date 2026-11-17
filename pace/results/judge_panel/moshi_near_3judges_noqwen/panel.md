# Judge panel: deepseek x 3, gpt4o x 1, mimo x 3 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

Labels folded onto the class they start with: `C_UNCERTAIN_HANDling` x 3, `C.RESUME` x 1.

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| deepseek | 3 | 73% | 0.59 | 0.59 | 85% | 0.70 | 13 |
| gpt4o | 1 | - | - | - | - | - | - |
| mimo | 3 | 78% | 0.64 | 0.64 | 86% | 0.72 | 9 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| deepseek vs gpt4o | 75% | 0.60 | 85% | 0.69 |
| deepseek vs mimo | 73% | 0.57 | 85% | 0.69 |
| gpt4o vs mimo | 75% | 0.59 | 87% | 0.73 |
| all 3 judges, Fleiss kappa | - | 0.58 | - | 0.70 |

## The panel

Disputed (tie between judges on the four classes): 9 of 252; unstable within a judge: deepseek 13, gpt4o 0, mimo 9.
Agreement with gpt4o.1: panel 90% 4-class / 93% binary on the 243 undisputed clips; deepseek 75% / 85%; gpt4o 100% / 100%; mimo 75% / 87%.

| task | n | Respond deepseek | Respond gpt4o | Respond mimo | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|---|---|
| st_near_plain | 126 | 60% | 58% | 58% | 57% (3) | 57% (0) | 17 / 1 / 22 |
| int_near | 126 | 43% | 48% | 52% | 50% (6) | 50% (0) | 17 / 2 / 25 |

| Sep (points) | deepseek | gpt4o | mimo | panel | by vote |
|---|---|---|---|---|---|
| int_near − st_near_plain | -17 | -10 | -6 | -7 | -7 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 3); respond_share = share of the 7 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | no even split possible (odd panel) | 0 | 0% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 57 | 23% |
| any | contested, or any pass of any judge differs from the others | 138 | 55% |
| agreed | every pass of every judge gives the same class | 114 | 45% |

Vote split: 3:0 196, 2:1 56. respond_share: 0.3 <= share <= 0.7 23, all passes agree (share 0 or 1) 152, share in (0, 0.3) or (0.7, 1) 77.

## Human sheet

`pace/results/judge_panel/moshi_near_3judges_noqwen/sheet.csv`: resume_int 22, agreed_sample 30, disputed 53 (105 rows of 252 clips; disputed = tier contested, 57 clips in all, those already in an earlier group left out); resume_int: 22 clips qualify. Audio paths relative to input root `F:/Learn/ece6256finalproject/data/data/synth/fdb_test_v0` (input.wav) and output root `F:/Learn/ece6256finalproject/ice/unpacked/runs/moshi_synth_test_v0/raw` (output.wav); seed 0.
