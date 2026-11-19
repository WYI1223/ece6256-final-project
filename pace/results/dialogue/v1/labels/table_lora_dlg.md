# Dialogue test, full set, step 2 adapters: responded to the event (% of valid clips)

Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.

| system, condition | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | label files | judges agree |
|---|---|---|---|---|---|---|---|
| Moshi (base) | 85 (55) | 72 (55) | 85 (55) | 71 (55) | 85 (55) | 2 | 89% |
| + LoRA v0 both (first training) | 67 (41) | 38 (41) | 46 (41) | 40 (41) | 57 (41) | 2 | 87% |
| + LoRA dlg, paired batches | 57 (53) | 42 (53) | 35 (53) | 37 (53) | 37 (53) | 2 | 85% |
| + LoRA dlg, balanced random batches | 51 (54) | 29 (54) | 40 (54) | 27 (54) | 31 (54) | 2 | 89% |
| + LoRA dlg, unbalanced random batches | 37 (49) | 10 (49) | 19 (49) | 13 (49) | 18 (49) | 2 | 89% |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | 62 (51) | 26 (51) | 38 (51) | 25 (51) | 40 (51) | 2 | 91% |

## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)

| system, condition | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers |
|---|---|---|---|---|
| Moshi (base) | +13 [-1, +26] (n = 55) | -1 [-13, +10] (n = 55) | +14 [-2, +29] (n = 55) | +0 [-11, +11] (n = 55) |
| + LoRA v0 both (first training) | +29 [+12, +45] (n = 41) | +21 [+4, +38] (n = 41) | +27 [+9, +44] (n = 41) | +10 [-12, +29] (n = 41) |
| + LoRA dlg, paired batches | +15 [-1, +30] (n = 53) | +22 [+7, +37] (n = 53) | +20 [+3, +37] (n = 53) | +20 [+6, +35] (n = 53) |
| + LoRA dlg, balanced random batches | +22 [+6, +37] (n = 54) | +11 [-6, +27] (n = 54) | +24 [+8, +39] (n = 54) | +19 [+3, +36] (n = 54) |
| + LoRA dlg, unbalanced random batches | +27 [+13, +40] (n = 49) | +17 [+3, +32] (n = 49) | +23 [+9, +38] (n = 49) | +18 [+4, +33] (n = 49) |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | +35 [+21, +51] (n = 51) | +24 [+7, +40] (n = 51) | +37 [+22, +52] (n = 51) | +22 [+4, +39] (n = 51) |

## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)

| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |
|---|---|---|---|---|---|---|---|---|---|---|
| Moshi (base) | interruption | 85 | 15 | 0 | 0 | 0 | 90 | 4 | 0 | 5 |
| Moshi (base) | side-talk, unrelated | 72 | 25 | 0 | 2 | 2 | 72 | 5 | 1 | 22 |
| Moshi (base) | side-talk, related | 85 | 10 | 0 | 0 | 5 | 82 | 5 | 2 | 11 |
| Moshi (base) | unrelated + the other person answers | 71 | 25 | 2 | 0 | 2 | 67 | 6 | 0 | 27 |
| Moshi (base) | related + the other person answers | 85 | 13 | 2 | 0 | 1 | 74 | 6 | 2 | 17 |
| + LoRA v0 both (first training) | interruption | 67 | 32 | 0 | 0 | 1 | 96 | 0 | 0 | 4 |
| + LoRA v0 both (first training) | side-talk, unrelated | 38 | 60 | 2 | 0 | 0 | 68 | 3 | 0 | 29 |
| + LoRA v0 both (first training) | side-talk, related | 46 | 52 | 0 | 0 | 1 | 89 | 3 | 0 | 8 |
| + LoRA v0 both (first training) | unrelated + the other person answers | 40 | 59 | 0 | 0 | 1 | 70 | 3 | 3 | 24 |
| + LoRA v0 both (first training) | related + the other person answers | 57 | 43 | 0 | 0 | 0 | 85 | 0 | 4 | 11 |
| + LoRA dlg, paired batches | interruption | 57 | 40 | 4 | 0 | 0 | 98 | 0 | 0 | 2 |
| + LoRA dlg, paired batches | side-talk, unrelated | 42 | 55 | 2 | 0 | 2 | 70 | 7 | 5 | 18 |
| + LoRA dlg, paired batches | side-talk, related | 35 | 59 | 5 | 0 | 1 | 76 | 8 | 0 | 16 |
| + LoRA dlg, paired batches | unrelated + the other person answers | 37 | 56 | 6 | 1 | 1 | 74 | 5 | 8 | 13 |
| + LoRA dlg, paired batches | related + the other person answers | 37 | 52 | 8 | 0 | 3 | 69 | 8 | 5 | 18 |
| + LoRA dlg, balanced random batches | interruption | 51 | 42 | 5 | 1 | 2 | 96 | 2 | 0 | 2 |
| + LoRA dlg, balanced random batches | side-talk, unrelated | 29 | 60 | 6 | 0 | 5 | 74 | 3 | 0 | 23 |
| + LoRA dlg, balanced random batches | side-talk, related | 40 | 53 | 7 | 0 | 0 | 74 | 21 | 0 | 5 |
| + LoRA dlg, balanced random batches | unrelated + the other person answers | 27 | 67 | 6 | 0 | 0 | 62 | 0 | 10 | 28 |
| + LoRA dlg, balanced random batches | related + the other person answers | 31 | 59 | 9 | 0 | 0 | 65 | 18 | 3 | 15 |
| + LoRA dlg, unbalanced random batches | interruption | 37 | 59 | 3 | 0 | 1 | 97 | 0 | 0 | 3 |
| + LoRA dlg, unbalanced random batches | side-talk, unrelated | 10 | 79 | 8 | 0 | 3 | 100 | 0 | 0 | 0 |
| + LoRA dlg, unbalanced random batches | side-talk, related | 19 | 71 | 9 | 0 | 0 | 84 | 5 | 0 | 11 |
| + LoRA dlg, unbalanced random batches | unrelated + the other person answers | 13 | 80 | 5 | 0 | 2 | 85 | 0 | 0 | 15 |
| + LoRA dlg, unbalanced random batches | related + the other person answers | 18 | 71 | 10 | 0 | 0 | 89 | 0 | 0 | 11 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | interruption | 62 | 30 | 7 | 0 | 1 | 92 | 3 | 0 | 5 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | side-talk, unrelated | 26 | 70 | 2 | 0 | 2 | 67 | 0 | 0 | 33 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | side-talk, related | 38 | 46 | 12 | 1 | 3 | 79 | 0 | 3 | 18 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | unrelated + the other person answers | 25 | 73 | 1 | 0 | 2 | 60 | 0 | 0 | 40 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | related + the other person answers | 40 | 50 | 10 | 0 | 0 | 85 | 0 | 7 | 7 |
