# Dialogue test, full set, base Moshi: gate rules (extrapolation)

Responded to the event, % of valid clips; 55 scripts valid in every event cell. Branch B: EXTRAPOLATED (branch B assumed not to respond; not a measurement). Separation = interruption minus the mean of the four side-talk cells, paired over scripts, 95% bootstrap interval. Blocked = clips for which the rule withholds the event line (interruption / the four side-talk cells together).

| gate rule | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | separation | blocked: interruption | blocked: side-talk |
|---|---|---|---|---|---|---|---|---|
| no gate (branch A) | 85 | 72 | 85 | 71 | 85 | +6 [-5, +16] | 0 / 55 | 0 / 220 |
| probe gate, threshold 0 | 74 | 0 | 4 | 2 | 4 | +71 [+60, +83] | 6 / 55 | 212 / 220 |
| probe gate, threshold -2 | 83 | 5 | 13 | 5 | 11 | +74 [+63, +84] | 1 / 55 | 190 / 220 |
| oracle gate | 85 | 0 | 0 | 0 | 0 | +85 [+75, +94] | 0 / 55 | 220 / 220 |
| shuffled probe scores, threshold 0 (mean of 1000 draws) | 27 | 23 | 28 | 23 | 27 | +2 [-2, +5] | 38 / 55 | 149 / 220 |
| text gate (bag of words on the script's wording, logit 0) | 77 | 10 | 16 | 5 | 15 | +66 [+53, +77] | 6 / 55 | 186 / 220 |
