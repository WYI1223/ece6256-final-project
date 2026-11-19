# Dialogue test, full set, base Moshi: gate rules, branch B = online

Responded to the event, % of valid clips; 55 scripts valid in every event cell. Branch B: measured (branch B judged). Separation = interruption minus the mean of the four side-talk cells, paired over scripts, 95% bootstrap interval. Blocked = clips for which the rule withholds the event line (interruption / the four side-talk cells together).

| gate rule | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | separation | blocked: interruption | blocked: side-talk |
|---|---|---|---|---|---|---|---|---|
| no gate (branch A) | 81 | 68 | 85 | 69 | 82 | +5 [-7, +16] | 0 / 55 | 0 / 220 |
| probe gate, threshold 0 | 76 | 13 | 22 | 15 | 35 | +55 [+45, +65] | 6 / 55 | 212 / 220 |
| probe gate, threshold -2 | 79 | 18 | 28 | 19 | 37 | +53 [+43, +64] | 1 / 55 | 192 / 220 |
| oracle gate | 81 | 13 | 18 | 14 | 34 | +61 [+51, +71] | 0 / 55 | 220 / 220 |
| shuffled probe scores, threshold 0 (mean of 1000 draws) | 54 | 30 | 40 | 31 | 49 | +16 [+6, +26] | 38 / 55 | 149 / 220 |
| text gate (bag of words on the script's wording, logit 0) | 76 | 18 | 27 | 16 | 39 | +51 [+39, +62] | 6 / 55 | 186 / 220 |
