# Dialogue test, full set, base Moshi: gate rules, branch B = ideal

Responded to the event, % of valid clips; 55 scripts valid in every event cell. Branch B: measured (branch B judged). Separation = interruption minus the mean of the four side-talk cells, paired over scripts, 95% bootstrap interval. Blocked = clips for which the rule withholds the event line (interruption / the four side-talk cells together).

| gate rule | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | separation | blocked: interruption | blocked: side-talk |
|---|---|---|---|---|---|---|---|---|
| no gate (branch A) | 81 | 68 | 85 | 69 | 82 | +5 [-7, +16] | 0 / 55 | 0 / 220 |
| probe gate, threshold 0 | 74 | 0 | 5 | 10 | 16 | +66 [+54, +77] | 6 / 55 | 212 / 220 |
| probe gate, threshold -2 | 79 | 5 | 13 | 12 | 22 | +66 [+55, +77] | 1 / 55 | 192 / 220 |
| oracle gate | 81 | 0 | 2 | 8 | 13 | +75 [+65, +85] | 0 / 55 | 220 / 220 |
| shuffled probe scores, threshold 0 (mean of 1000 draws) | 31 | 22 | 29 | 28 | 35 | +2 [-3, +8] | 38 / 55 | 149 / 220 |
| text gate (bag of words on the script's wording, logit 0) | 77 | 7 | 18 | 13 | 24 | +62 [+50, +72] | 6 / 55 | 186 / 220 |
