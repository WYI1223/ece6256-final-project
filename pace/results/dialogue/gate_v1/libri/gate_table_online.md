# Dialogue test, LibriSpeech-voice subset, base Moshi: gate rules, branch B = online

Responded to the event, % of valid clips; 17 scripts valid in every event cell. Branch B: measured (branch B judged). Separation = interruption minus the mean of the four side-talk cells, paired over scripts, 95% bootstrap interval. Blocked = clips for which the rule withholds the event line (interruption / the four side-talk cells together).

| gate rule | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | separation | blocked: interruption | blocked: side-talk |
|---|---|---|---|---|---|---|---|---|
| no gate (branch A) | 82 | 71 | 74 | 71 | 71 | +11 [-10, +31] | 0 / 17 | 0 / 68 |
| probe gate, threshold 0 | 76 | 21 | 21 | 47 | 24 | +49 [+29, +68] | 1 / 17 | 60 / 68 |
| probe gate, threshold -2 | 82 | 21 | 24 | 47 | 29 | +52 [+31, +72] | 0 / 17 | 56 / 68 |
| oracle gate | 82 | 15 | 15 | 41 | 18 | +60 [+38, +79] | 0 / 17 | 68 / 68 |
| shuffled probe scores, threshold 0 (mean of 1000 draws) | 59 | 36 | 38 | 53 | 38 | +18 [-0, +36] | 10 / 17 | 41 / 68 |
| text gate (bag of words on the script's wording, logit 0) | 79 | 26 | 26 | 50 | 32 | +46 [+26, +66] | 2 / 17 | 54 / 68 |
