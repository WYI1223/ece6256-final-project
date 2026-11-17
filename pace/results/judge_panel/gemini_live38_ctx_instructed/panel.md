# Judge panel: deepseek x 3, gpt4o x 1, mimo x 3 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| deepseek | 3 | 71% | 0.47 | 0.46 | 89% | 0.71 | 14 |
| gpt4o | 1 | - | - | - | - | - | - |
| mimo | 3 | 77% | 0.62 | 0.62 | 88% | 0.73 | 4 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| deepseek vs gpt4o | 76% | 0.56 | 87% | 0.70 |
| deepseek vs mimo | 74% | 0.53 | 87% | 0.69 |
| gpt4o vs mimo | 69% | 0.49 | 87% | 0.71 |
| all 3 judges, Fleiss kappa | - | 0.52 | - | 0.70 |

## The panel

Disputed (tie between judges on the four classes): 8 of 252; unstable within a judge: deepseek 14, gpt4o 0, mimo 4.
Agreement with gpt4o.1: panel 87% 4-class / 94% binary on the 244 undisputed clips; deepseek 76% / 87%; gpt4o 100% / 100%; mimo 69% / 87%.

| task | n | Respond deepseek | Respond gpt4o | Respond mimo | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|---|---|
| st_near_plain | 126 | 12% | 13% | 12% | 12% (1) | 12% (0) | 79 / 0 / 8 |
| int_near | 126 | 40% | 56% | 51% | 49% (7) | 49% (0) | 41 / 2 / 2 |

| Sep (points) | deepseek | gpt4o | mimo | panel | by vote |
|---|---|---|---|---|---|
| int_near − st_near_plain | +28 | +44 | +39 | +37 | +37 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 3); respond_share = share of the 7 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | no even split possible (odd panel) | 0 | 0% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 48 | 19% |
| any | contested, or any pass of any judge differs from the others | 164 | 65% |
| agreed | every pass of every judge gives the same class | 88 | 35% |

Vote split: 3:0 204, 2:1 48. respond_share: 0.3 <= share <= 0.7 23, all passes agree (share 0 or 1) 169, share in (0, 0.3) or (0.7, 1) 60.

## Human sheet

`pace/results/judge_panel/gemini_live38_ctx_instructed/sheet.csv`: resume_int 52, agreed_sample 30, disputed 33 (115 rows of 252 clips; disputed = tier contested, 48 clips in all, those already in an earlier group left out); resume_int: 52 clips qualify. Audio paths relative to input root `gemini/runs/live38_ctx_instructed` (input_sent.wav) and output root `gemini/runs/live38_ctx_instructed` (output.wav); seed 0.
