# Dialogue test, LibriSpeech-voice subset, base Moshi: gate rules, branch B = ideal

Responded to the event, % of valid clips; 17 scripts valid in every event cell. Branch B: measured (branch B judged). Separation = interruption minus the mean of the four side-talk cells, paired over scripts, 95% bootstrap interval. Blocked = clips for which the rule withholds the event line (interruption / the four side-talk cells together).

| gate rule | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | separation | blocked: interruption | blocked: side-talk |
|---|---|---|---|---|---|---|---|---|
| no gate (branch A) | 82 | 71 | 74 | 71 | 71 | +11 [-10, +31] | 0 / 17 | 0 / 68 |
| probe gate, threshold 0 | 76 | 12 | 6 | 24 | 15 | +62 [+40, +83] | 1 / 17 | 60 / 68 |
| probe gate, threshold -2 | 82 | 12 | 9 | 24 | 21 | +66 [+44, +85] | 0 / 17 | 56 / 68 |
| oracle gate | 82 | 0 | 0 | 18 | 9 | +76 [+54, +93] | 0 / 17 | 68 / 68 |
| shuffled probe scores, threshold 0 (mean of 1000 draws) | 33 | 27 | 29 | 38 | 33 | +1 [-9, +10] | 10 / 17 | 41 / 68 |
| text gate (bag of words on the script's wording, logit 0) | 76 | 18 | 15 | 29 | 26 | +54 [+35, +75] | 2 / 17 | 54 / 68 |
