# Judge panel: deepseek x 3, gpt4o x 1, mimo x 3 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| deepseek | 3 | 77% | 0.53 | 0.53 | 85% | 0.65 | 5 |
| gpt4o | 1 | - | - | - | - | - | - |
| mimo | 3 | 86% | 0.69 | 0.69 | 91% | 0.77 | 1 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| deepseek vs gpt4o | 84% | 0.63 | 90% | 0.75 |
| deepseek vs mimo | 82% | 0.59 | 89% | 0.73 |
| gpt4o vs mimo | 83% | 0.61 | 89% | 0.72 |
| all 3 judges, Fleiss kappa | - | 0.61 | - | 0.73 |

## The panel

Disputed (tie between judges on the four classes): 8 of 252; unstable within a judge: deepseek 5, gpt4o 0, mimo 1.
Agreement with gpt4o.1: panel 94% 4-class / 96% binary on the 244 undisputed clips; deepseek 84% / 90%; gpt4o 100% / 100%; mimo 83% / 89%.

| task | n | Respond deepseek | Respond gpt4o | Respond mimo | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|---|---|
| st_near_plain | 126 | 87% | 88% | 89% | 89% (2) | 89% (0) | 8 / 0 / 2 |
| int_near | 126 | 53% | 59% | 56% | 57% (6) | 57% (0) | 29 / 3 / 6 |

| Sep (points) | deepseek | gpt4o | mimo | panel | by vote |
|---|---|---|---|---|---|
| int_near − st_near_plain | -34 | -29 | -33 | -32 | -32 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 3); respond_share = share of the 7 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | no even split possible (odd panel) | 0 | 0% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 41 | 16% |
| any | contested, or any pass of any judge differs from the others | 121 | 48% |
| agreed | every pass of every judge gives the same class | 131 | 52% |

Vote split: 3:0 211, 2:1 41. respond_share: 0.3 <= share <= 0.7 14, all passes agree (share 0 or 1) 160, share in (0, 0.3) or (0.7, 1) 78.

## Human sheet

`pace/results/judge_panel/gemini_live38/sheet.csv`: resume_int 37, agreed_sample 30, disputed 35 (102 rows of 252 clips; disputed = tier contested, 41 clips in all, those already in an earlier group left out); resume_int: 37 clips qualify. Audio paths relative to input root `gemini/runs/live38` (input_sent.wav) and output root `gemini/runs/live38` (output.wav); seed 0.
