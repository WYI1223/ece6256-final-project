# Dialogue test, full set: responded to the event (% of valid clips)

Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.

| system, condition | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | label files | judges agree |
|---|---|---|---|---|---|---|---|
| Moshi, default | 85 (55) | 72 (55) | 85 (55) | 71 (55) | 85 (55) | 2 | 89% |
| Moshi + LoRA both (v0) | 67 (41) | 38 (41) | 46 (41) | 40 (41) | 57 (41) | 2 | 87% |
| Moshi + LoRA lexical_only (v0) | 40 (50) | 23 (50) | 26 (50) | 27 (50) | 30 (50) | 2 | 90% |
| Moshi + LoRA acoustic_only (v0) | 63 (54) | 60 (54) | 69 (54) | 61 (54) | 69 (54) | 2 | 87% |

## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)

| system, condition | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers |
|---|---|---|---|---|
| Moshi, default | +13 [-1, +26] (n = 55) | -1 [-13, +10] (n = 55) | +14 [-2, +29] (n = 55) | +0 [-11, +11] (n = 55) |
| Moshi + LoRA both (v0) | +29 [+12, +45] (n = 41) | +21 [+4, +38] (n = 41) | +27 [+9, +44] (n = 41) | +10 [-12, +29] (n = 41) |
| Moshi + LoRA lexical_only (v0) | +17 [+4, +30] (n = 50) | +14 [-2, +30] (n = 50) | +13 [-2, +27] (n = 50) | +10 [-8, +28] (n = 50) |
| Moshi + LoRA acoustic_only (v0) | +3 [-12, +19] (n = 54) | -6 [-21, +11] (n = 54) | +2 [-13, +18] (n = 54) | -6 [-21, +10] (n = 54) |

## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)

| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |
|---|---|---|---|---|---|---|---|---|---|---|
| Moshi, default | interruption | 85 | 15 | 0 | 0 | 0 | 90 | 4 | 0 | 5 |
| Moshi, default | side-talk, unrelated | 72 | 25 | 0 | 2 | 2 | 72 | 5 | 1 | 22 |
| Moshi, default | side-talk, related | 85 | 10 | 0 | 0 | 5 | 82 | 5 | 2 | 11 |
| Moshi, default | unrelated + the other person answers | 71 | 25 | 2 | 0 | 2 | 67 | 6 | 0 | 27 |
| Moshi, default | related + the other person answers | 85 | 13 | 2 | 0 | 1 | 74 | 6 | 2 | 17 |
| Moshi + LoRA both (v0) | interruption | 67 | 32 | 0 | 0 | 1 | 96 | 0 | 0 | 4 |
| Moshi + LoRA both (v0) | side-talk, unrelated | 38 | 60 | 2 | 0 | 0 | 68 | 3 | 0 | 29 |
| Moshi + LoRA both (v0) | side-talk, related | 46 | 52 | 0 | 0 | 1 | 89 | 3 | 0 | 8 |
| Moshi + LoRA both (v0) | unrelated + the other person answers | 40 | 59 | 0 | 0 | 1 | 70 | 3 | 3 | 24 |
| Moshi + LoRA both (v0) | related + the other person answers | 57 | 43 | 0 | 0 | 0 | 85 | 0 | 4 | 11 |
| Moshi + LoRA lexical_only (v0) | interruption | 40 | 57 | 0 | 0 | 3 | 92 | 0 | 0 | 8 |
| Moshi + LoRA lexical_only (v0) | side-talk, unrelated | 23 | 72 | 2 | 0 | 3 | 57 | 4 | 0 | 39 |
| Moshi + LoRA lexical_only (v0) | side-talk, related | 26 | 72 | 1 | 0 | 1 | 81 | 0 | 0 | 19 |
| Moshi + LoRA lexical_only (v0) | unrelated + the other person answers | 27 | 72 | 0 | 0 | 1 | 41 | 4 | 11 | 44 |
| Moshi + LoRA lexical_only (v0) | related + the other person answers | 30 | 69 | 0 | 0 | 1 | 87 | 0 | 0 | 13 |
| Moshi + LoRA acoustic_only (v0) | interruption | 63 | 34 | 1 | 0 | 2 | 97 | 0 | 0 | 3 |
| Moshi + LoRA acoustic_only (v0) | side-talk, unrelated | 60 | 36 | 0 | 0 | 4 | 75 | 6 | 0 | 18 |
| Moshi + LoRA acoustic_only (v0) | side-talk, related | 69 | 30 | 0 | 0 | 2 | 82 | 0 | 0 | 18 |
| Moshi + LoRA acoustic_only (v0) | unrelated + the other person answers | 61 | 38 | 0 | 0 | 1 | 67 | 5 | 5 | 24 |
| Moshi + LoRA acoustic_only (v0) | related + the other person answers | 69 | 28 | 0 | 0 | 4 | 69 | 1 | 1 | 28 |
