# Dialogue test, full set, listen_tag adapter with the tag written: A = "to me" written, B = "not to me" written

Responded to the event, % of valid clips; 52 scripts valid in every event cell. Branch B: measured (branch B judged). Separation = interruption minus the mean of the four side-talk cells, paired over scripts, 95% bootstrap interval. Blocked = clips for which the rule withholds the event line (interruption / the four side-talk cells together).

| gate rule | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | separation | blocked: interruption | blocked: side-talk |
|---|---|---|---|---|---|---|---|---|
| no gate (branch A) | 68 | 17 | 40 | 16 | 39 | +40 [+27, +53] | 0 / 52 | 0 / 208 |
| probe gate, threshold 0 | 61 | 8 | 8 | 8 | 11 | +52 [+41, +64] | 7 / 52 | 202 / 208 |
| oracle gate | 68 | 8 | 8 | 8 | 11 | +60 [+48, +71] | 0 / 52 | 208 / 208 |
| reversed oracle (interruptions get B, side-talk gets A) | 39 | 17 | 40 | 16 | 39 | +11 [-3, +25] | 52 / 52 | 0 / 208 |
| always B | 39 | 8 | 8 | 8 | 11 | +31 [+20, +44] | 52 / 52 | 208 / 208 |
| shuffled probe scores, threshold 0 (mean of 1000 draws) | 48 | 11 | 18 | 10 | 20 | +34 [+24, +44] | 36 / 52 | 144 / 208 |
| text gate (bag of words on the script's wording, logit 0) | 64 | 10 | 10 | 10 | 15 | +53 [+40, +66] | 5 / 52 | 178 / 208 |
