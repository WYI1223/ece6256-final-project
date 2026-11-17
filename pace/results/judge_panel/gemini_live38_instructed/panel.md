# Judge panel: deepseek x 3, gpt4o x 1, mimo x 3 on 252 clips (st_near_plain, int_near)

Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the judges (a tie = disputed).

## Within each judge (repeated passes)

| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |
|---|---|---|---|---|---|---|---|
| deepseek | 3 | 79% | 0.66 | 0.66 | 89% | 0.77 | 5 |
| gpt4o | 1 | - | - | - | - | - | - |
| mimo | 3 | 80% | 0.69 | 0.69 | 91% | 0.82 | 11 |

## Between judges (per-judge majority labels)

| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |
|---|---|---|---|---|
| deepseek vs gpt4o | 81% | 0.69 | 90% | 0.80 |
| deepseek vs mimo | 78% | 0.66 | 90% | 0.81 |
| gpt4o vs mimo | 78% | 0.65 | 88% | 0.77 |
| all 3 judges, Fleiss kappa | - | 0.67 | - | 0.79 |

## The panel

Disputed (tie between judges on the four classes): 10 of 252; unstable within a judge: deepseek 5, gpt4o 0, mimo 11.
Agreement with gpt4o.1: panel 92% 4-class / 96% binary on the 242 undisputed clips; deepseek 81% / 90%; gpt4o 100% / 100%; mimo 78% / 88%.

| task | n | Respond deepseek | Respond gpt4o | Respond mimo | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |
|---|---|---|---|---|---|---|---|
| st_near_plain | 126 | 45% | 47% | 48% | 48% (0) | 48% (0) | 42 / 2 / 8 |
| int_near | 126 | 48% | 56% | 52% | 51% (10) | 51% (0) | 22 / 13 / 6 |

| Sep (points) | deepseek | gpt4o | mimo | panel | by vote |
|---|---|---|---|---|---|
| int_near − st_near_plain | +2 | +10 | +4 | +2 | +2 |

## Dispute tiers (Respond vs rest)

binary_votes = judges whose label is Respond (of 3); respond_share = share of the 7 passes per clip that are Respond.

| tier | rule | clips | share |
|---|---|---|---|
| binary_tie | no even split possible (odd panel) | 0 | 0% |
| contested | binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7 | 39 | 15% |
| any | contested, or any pass of any judge differs from the others | 131 | 52% |
| agreed | every pass of every judge gives the same class | 121 | 48% |

Vote split: 3:0 213, 2:1 39. respond_share: 0.3 <= share <= 0.7 10, all passes agree (share 0 or 1) 172, share in (0, 0.3) or (0.7, 1) 70.

## Human sheet

`pace/results/judge_panel/gemini_live38_instructed/sheet.csv`: resume_int 28, agreed_sample 30, disputed 35 (93 rows of 252 clips; disputed = tier contested, 39 clips in all, those already in an earlier group left out); resume_int: 28 clips qualify. Audio paths relative to input root `gemini/runs/live38_instructed` (input_sent.wav) and output root `gemini/runs/live38_instructed` (output.wav); seed 0.
