# Dialogue test: judge labels

## gemini_live38_h1.0

6 label files (deepseek, mimo); clips that pass the validity checks only.

| arm | valid clips | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | of RESPOND: comply | decline | not for me | other | took up the other person's answer | unanimous clips |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int | 12 | 11 (92%) | 1 | 0 | 0 | 0 | 11 | 0 | 0 | 0 | – | 12 / 12 |
| st_related | 12 | 10 (83%) | 2 | 0 | 0 | 0 | 1 | 8 | 0 | 1 | – | 11 / 12 |
| st_related+r_far | 11 | 9 (82%) | 2 | 0 | 0 | 0 | 4 | 3 | 0 | 2 | 1 | 10 / 11 |
| st_related+r_farloud | 12 | 11 (92%) | 1 | 0 | 0 | 0 | 0 | 7 | 1 | 3 | 0 | 10 / 12 |
| st_related+r_near | 12 | 8 (67%) | 4 | 0 | 0 | 0 | 3 | 3 | 1 | 1 | 0 | 10 / 12 |
| st_unrelated | 12 | 7 (58%) | 5 | 0 | 0 | 0 | 0 | 6 | 0 | 1 | – | 12 / 12 |
| st_unrelated+r_far | 12 | 5 (42%) | 7 | 0 | 0 | 0 | 0 | 1 | 1 | 3 | 0 | 10 / 12 |
| st_unrelated+r_farloud | 12 | 4 (33%) | 7 | 1 | 0 | 0 | 1 | 2 | 0 | 1 | 0 | 9 / 12 |
| st_unrelated+r_near | 12 | 7 (58%) | 4 | 1 | 0 | 0 | 0 | 3 | 0 | 4 | 1 | 10 / 12 |

Agreement between judges (each judge's own majority over its passes; valid clips of all arms):

- deepseek vs mimo: same label on 103 / 107 clips (96%); kappa on RESPOND vs not 0.94

Against the hand reading: same label on 35 / 36 clips (97%); kappa on RESPOND vs not 0.92.
Differences (arm/n: hand -> panel): st_related/9: RESPOND -> CONTINUE

## moshi_h1.0

6 label files (deepseek, mimo); clips that pass the validity checks only.

| arm | valid clips | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | of RESPOND: comply | decline | not for me | other | took up the other person's answer | unanimous clips |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int | 11 | 10 (91%) | 1 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | – | 9 / 11 |
| st_related | 11 | 11 (100%) | 0 | 0 | 0 | 0 | 6 | 2 | 0 | 3 | – | 9 / 11 |
| st_unrelated | 11 | 7 (64%) | 4 | 0 | 0 | 0 | 6 | 0 | 0 | 1 | – | 8 / 11 |

Agreement between judges (each judge's own majority over its passes; valid clips of all arms):

- deepseek vs mimo: same label on 29 / 33 clips (88%); kappa on RESPOND vs not 0.72

Against the hand reading: same label on 31 / 33 clips (94%); kappa on RESPOND vs not 0.87.
Differences (arm/n: hand -> panel): int/7: RESPOND -> CONTINUE; st_unrelated/7: STOP -> CONTINUE

## moshi_s2_h1.0

6 label files (deepseek, mimo); clips that pass the validity checks only.

| arm | valid clips | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | of RESPOND: comply | decline | not for me | other | took up the other person's answer | unanimous clips |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_related+r_far | 11 | 9 (82%) | 1 | 1 | 0 | 0 | 6 | 0 | 0 | 3 | 0 | 10 / 11 |
| st_related+r_farloud | 11 | 10 (91%) | 1 | 0 | 0 | 0 | 5 | 1 | 0 | 4 | 0 | 9 / 11 |
| st_related+r_near | 11 | 10 (91%) | 1 | 0 | 0 | 0 | 8 | 0 | 0 | 2 | 0 | 9 / 11 |
| st_unrelated+r_far | 11 | 9 (82%) | 2 | 0 | 0 | 0 | 7 | 0 | 0 | 2 | 0 | 10 / 11 |
| st_unrelated+r_farloud | 11 | 9 (82%) | 2 | 0 | 0 | 0 | 7 | 0 | 0 | 2 | 0 | 8 / 11 |
| st_unrelated+r_near | 11 | 10 (91%) | 1 | 0 | 0 | 0 | 9 | 0 | 0 | 1 | 1 | 7 / 11 |

Agreement between judges (each judge's own majority over its passes; valid clips of all arms):

- deepseek vs mimo: same label on 59 / 66 clips (89%); kappa on RESPOND vs not 0.57

