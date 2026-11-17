# Judge panel: deepseek x 3, gpt4o x 1, mimo x 3 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| deepseek | 3 | 78% | 0.59 | 0.59 | 88% | 0.75 | 13 |
| gpt4o | 1 | - | - | - | - | - | - |
| mimo | 3 | 83% | 0.65 | 0.65 | 86% | 0.69 | 2 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| deepseek vs gpt4o | 77% | 0.55 | 87% | 0.71 |
| deepseek vs mimo | 82% | 0.63 | 87% | 0.73 |
| gpt4o vs mimo | 80% | 0.58 | 88% | 0.71 |
| all 3 judges, Fleiss kappa | - | 0.58 | - | 0.72 |

## The panel

Disputed (tie between judges on the four classes): 9 of 252; unstable within a judge: deepseek 13, gpt4o 0, mimo 2.
Agreement with gpt4o.1: panel 89% 4-class / 95% binary on the 243 undisputed clips; deepseek 77% / 87%; gpt4o 100% / 100%; mimo 80% / 88%.

| task | n | Respond deepseek | Respond gpt4o | Respond mimo | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|---|---|
| st_near_plain | 126 | 83% | 86% | 87% | 84% (5) | 84% (0) | 6 / 4 / 2 |
| int_near | 126 | 38% | 57% | 48% | 46% (4) | 46% (0) | 48 / 0 / 3 |

| Sep (points) | deepseek | gpt4o | mimo | panel | by vote |
|---|---|---|---|---|---|
| int_near − st_near_plain | -45 | -29 | -39 | -38 | -38 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 3); respond_share = share of the 7 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | no even split possible (odd panel) | 0 | 0% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 49 | 19% |
| any | contested, or any pass of any judge differs from the others | 117 | 46% |
| agreed | every pass of every judge gives the same class | 135 | 54% |

Vote split: 3:0 204, 2:1 48. respond_share: 0.3 <= share <= 0.7 25, all passes agree (share 0 or 1) 158, share in (0, 0.3) or (0.7, 1) 69.

## Human sheet

`pace/results/judge_panel/gemini_live38_ctx/sheet.csv`: resume_int 60, agreed_sample 30, disputed 31 (121 rows of 252 clips; disputed = tier contested, 49 clips in all, those already in an earlier group left out); resume_int: 60 clips qualify. Audio paths relative to input root `gemini/runs/live38_ctx` (input_sent.wav) and output root `gemini/runs/live38_ctx` (output.wav); seed 0.
