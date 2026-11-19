# Dialogue test protocol on 60 training scripts (seen in training), paired adapter: responded to the event (% of valid clips)

Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.

| system, condition | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | label files | judges agree |
|---|---|---|---|---|---|---|---|
| LoRA dlg paired, 60 training scripts (seen) | 62 (56) | 25 (56) | 40 (56) | 29 (56) | 43 (56) | 2 | 88% |

## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)

| system, condition | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers |
|---|---|---|---|---|
| LoRA dlg paired, 60 training scripts (seen) | +37 [+21, +52] (n = 56) | +21 [+5, +38] (n = 56) | +33 [+18, +48] (n = 56) | +19 [+3, +34] (n = 56) |

## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)

| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |
|---|---|---|---|---|---|---|---|---|---|---|
| LoRA dlg paired, 60 training scripts (seen) | interruption | 62 | 36 | 2 | 0 | 1 | 99 | 1 | 0 | 0 |
| LoRA dlg paired, 60 training scripts (seen) | side-talk, unrelated | 25 | 65 | 7 | 2 | 1 | 68 | 11 | 0 | 21 |
| LoRA dlg paired, 60 training scripts (seen) | side-talk, related | 40 | 51 | 7 | 0 | 2 | 93 | 0 | 0 | 7 |
| LoRA dlg paired, 60 training scripts (seen) | unrelated + the other person answers | 29 | 67 | 4 | 0 | 0 | 62 | 0 | 0 | 38 |
| LoRA dlg paired, 60 training scripts (seen) | related + the other person answers | 43 | 54 | 4 | 0 | 0 | 92 | 0 | 0 | 8 |
