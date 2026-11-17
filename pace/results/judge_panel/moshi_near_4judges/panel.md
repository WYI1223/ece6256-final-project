# Judge panel: deepseek x 3, gpt4o x 1, mimo x 3, sf_qwen3_32b x 3 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

Labels folded onto the class they start with: `C_UNCERTAIN_HANDling` x 3, `C.RESUME` x 1.

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| deepseek | 3 | 73% | 0.59 | 0.59 | 85% | 0.70 | 13 |
| gpt4o | 1 | - | - | - | - | - | - |
| mimo | 3 | 78% | 0.64 | 0.64 | 86% | 0.72 | 9 |
| sf_qwen3_32b | 3 | 73% | 0.58 | 0.58 | 83% | 0.66 | 8 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| deepseek vs gpt4o | 75% | 0.60 | 85% | 0.69 |
| deepseek vs mimo | 73% | 0.57 | 85% | 0.69 |
| deepseek vs sf_qwen3_32b | 57% | 0.35 | 73% | 0.45 |
| gpt4o vs mimo | 75% | 0.59 | 87% | 0.73 |
| gpt4o vs sf_qwen3_32b | 56% | 0.34 | 74% | 0.48 |
| mimo vs sf_qwen3_32b | 55% | 0.33 | 73% | 0.47 |
| all 4 judges, Fleiss kappa | - | 0.45 | - | 0.58 |

## The panel

Disputed (tie between judges on the four classes): 22 of 252; unstable within a judge: deepseek 13, gpt4o 0, mimo 9, sf_qwen3_32b 8.
Agreement with gpt4o.1: panel 90% 4-class / 94% binary on the 230 undisputed clips; deepseek 75% / 85%; gpt4o 100% / 100%; mimo 75% / 87%; sf_qwen3_32b 56% / 74%.

| task | n | Respond deepseek | Respond gpt4o | Respond mimo | Respond sf_qwen3_32b | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|---|---|---|
| st_near_plain | 126 | 60% | 58% | 58% | 48% | 57% (8) | 55% (6) | 18 / 1 / 17 |
| int_near | 126 | 43% | 48% | 52% | 41% | 46% (14) | 41% (15) | 17 / 2 / 24 |

| Sep (points) | deepseek | gpt4o | mimo | sf_qwen3_32b | panel | by vote |
|---|---|---|---|---|---|---|
| int_near − st_near_plain | -17 | -10 | -6 | -6 | -11 | -13 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 4); respond_share = share of the 10 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | judges split 2:2 on Respond vs rest | 21 | 8% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 100 | 40% |
| any | contested, or any pass of any judge differs from the others | 193 | 77% |
| agreed | every pass of every judge gives the same class | 59 | 23% |

Vote split: 4:0 154, 3:1 77, 2:2 21. respond_share: 0.3 <= share <= 0.7 70, all passes agree (share 0 or 1) 99, share in (0, 0.3) or (0.7, 1) 83.

## Human sheet

`pace/results/judge_panel/moshi_near_4judges/sheet.csv`: resume_int 22, agreed_sample 30, disputed 94 (146 rows of 252 clips; disputed = tier contested, 100 clips in all, those already in an earlier group left out); resume_int: 22 clips qualify. Audio paths relative to input root `F:/Learn/ece6256finalproject/data/data/synth/fdb_test_v0` (input.wav) and output root `F:/Learn/ece6256finalproject/ice/unpacked/runs/moshi_synth_test_v0/raw` (output.wav); seed 0.
