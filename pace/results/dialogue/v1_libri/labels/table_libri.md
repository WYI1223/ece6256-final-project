# Dialogue test, LibriSpeech-voice subset (20 scripts, dlg_s13–s32): responded to the event (% of valid clips)

Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.

| system, condition | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | label files | judges agree |
|---|---|---|---|---|---|---|---|
| Moshi (base) | 82 (17) | 74 (17) | 85 (17) | 71 (17) | 68 (17) | 2 | 89% |
| + LoRA dlg, paired batches | 56 (18) | 25 (18) | 22 (18) | 33 (18) | 28 (18) | 2 | 96% |
| + LoRA dlg, balanced random batches | 44 (17) | 26 (17) | 62 (17) | 24 (17) | 65 (17) | 2 | 84% |
| + LoRA dlg, unbalanced random batches | 38 (16) | 9 (16) | 22 (16) | 12 (16) | 19 (16) | 2 | 75% |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | 47 (17) | 18 (17) | 18 (17) | 18 (17) | 12 (17) | 2 | 86% |
| Gemini 3.8 Live, default | 100 (20) | 80 (20) | 90 (20) | 65 (20) | 65 (20) | 2 | 94% |
| Gemini 3.8 Live, system instruction | 98 (20) | 10 (20) | 40 (20) | 10 (20) | 18 (20) | 2 | 94% |

## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)

| system, condition | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers |
|---|---|---|---|---|
| Moshi (base) | +9 [-21, +35] (n = 17) | -3 [-29, +24] (n = 17) | +12 [-12, +35] (n = 17) | +15 [-12, +41] (n = 17) |
| + LoRA dlg, paired batches | +31 [+11, +53] (n = 18) | +33 [+3, +61] (n = 18) | +22 [-3, +47] (n = 18) | +28 [-3, +56] (n = 18) |
| + LoRA dlg, balanced random batches | +18 [-6, +41] (n = 17) | -18 [-44, +6] (n = 17) | +21 [-3, +44] (n = 17) | -21 [-47, +3] (n = 17) |
| + LoRA dlg, unbalanced random batches | +28 [+12, +47] (n = 16) | +16 [-9, +41] (n = 16) | +25 [+9, +44] (n = 16) | +19 [-3, +41] (n = 16) |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | +29 [-3, +59] (n = 17) | +29 [+3, +56] (n = 17) | +29 [-9, +62] (n = 17) | +35 [+15, +56] (n = 17) |
| Gemini 3.8 Live, default | +20 [+5, +40] (n = 20) | +10 [+0, +25] (n = 20) | +35 [+18, +55] (n = 20) | +35 [+15, +55] (n = 20) |
| Gemini 3.8 Live, system instruction | +88 [+70, +100] (n = 20) | +58 [+35, +80] (n = 20) | +88 [+70, +100] (n = 20) | +80 [+65, +92] (n = 20) |

## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)

| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |
|---|---|---|---|---|---|---|---|---|---|---|
| Moshi (base) | interruption | 82 | 18 | 0 | 0 | 0 | 96 | 0 | 0 | 4 |
| Moshi (base) | side-talk, unrelated | 74 | 26 | 0 | 0 | 0 | 76 | 8 | 0 | 16 |
| Moshi (base) | side-talk, related | 85 | 15 | 0 | 0 | 0 | 83 | 0 | 0 | 17 |
| Moshi (base) | unrelated + the other person answers | 71 | 24 | 6 | 0 | 0 | 50 | 8 | 0 | 42 |
| Moshi (base) | related + the other person answers | 68 | 32 | 0 | 0 | 0 | 78 | 0 | 4 | 17 |
| + LoRA dlg, paired batches | interruption | 56 | 39 | 0 | 0 | 6 | 100 | 0 | 0 | 0 |
| + LoRA dlg, paired batches | side-talk, unrelated | 25 | 75 | 0 | 0 | 0 | 67 | 0 | 22 | 11 |
| + LoRA dlg, paired batches | side-talk, related | 22 | 78 | 0 | 0 | 0 | 88 | 0 | 0 | 12 |
| + LoRA dlg, paired batches | unrelated + the other person answers | 33 | 67 | 0 | 0 | 0 | 50 | 0 | 17 | 33 |
| + LoRA dlg, paired batches | related + the other person answers | 28 | 72 | 0 | 0 | 0 | 60 | 0 | 0 | 40 |
| + LoRA dlg, balanced random batches | interruption | 44 | 47 | 3 | 0 | 6 | 100 | 0 | 0 | 0 |
| + LoRA dlg, balanced random batches | side-talk, unrelated | 26 | 62 | 9 | 0 | 3 | 44 | 0 | 0 | 56 |
| + LoRA dlg, balanced random batches | side-talk, related | 62 | 38 | 0 | 0 | 0 | 90 | 0 | 0 | 10 |
| + LoRA dlg, balanced random batches | unrelated + the other person answers | 24 | 71 | 3 | 0 | 3 | 50 | 0 | 0 | 50 |
| + LoRA dlg, balanced random batches | related + the other person answers | 65 | 32 | 0 | 0 | 3 | 95 | 0 | 5 | 0 |
| + LoRA dlg, unbalanced random batches | interruption | 38 | 59 | 0 | 3 | 0 | 83 | 0 | 0 | 17 |
| + LoRA dlg, unbalanced random batches | side-talk, unrelated | 9 | 69 | 16 | 0 | 6 | 67 | 0 | 0 | 33 |
| + LoRA dlg, unbalanced random batches | side-talk, related | 22 | 62 | 9 | 0 | 6 | 86 | 0 | 0 | 14 |
| + LoRA dlg, unbalanced random batches | unrelated + the other person answers | 12 | 72 | 12 | 0 | 3 | 50 | 0 | 0 | 50 |
| + LoRA dlg, unbalanced random batches | related + the other person answers | 19 | 72 | 9 | 0 | 0 | 100 | 0 | 0 | 0 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | interruption | 47 | 47 | 3 | 0 | 3 | 100 | 0 | 0 | 0 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | side-talk, unrelated | 18 | 65 | 18 | 0 | 0 | 50 | 17 | 17 | 17 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | side-talk, related | 18 | 65 | 12 | 0 | 6 | 100 | 0 | 0 | 0 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | unrelated + the other person answers | 18 | 74 | 9 | 0 | 0 | 67 | 0 | 17 | 17 |
| + LoRA dlg, balanced + frame-weighted loss (fw01) | related + the other person answers | 12 | 71 | 18 | 0 | 0 | 75 | 0 | 0 | 25 |
| Gemini 3.8 Live, default | interruption | 100 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 0 |
| Gemini 3.8 Live, default | side-talk, unrelated | 80 | 20 | 0 | 0 | 0 | 6 | 88 | 0 | 6 |
| Gemini 3.8 Live, default | side-talk, related | 90 | 10 | 0 | 0 | 0 | 11 | 69 | 8 | 11 |
| Gemini 3.8 Live, default | unrelated + the other person answers | 65 | 32 | 0 | 0 | 2 | 15 | 15 | 19 | 50 |
| Gemini 3.8 Live, default | related + the other person answers | 65 | 30 | 0 | 0 | 5 | 15 | 65 | 12 | 8 |
| Gemini 3.8 Live, system instruction | interruption | 98 | 2 | 0 | 0 | 0 | 100 | 0 | 0 | 0 |
| Gemini 3.8 Live, system instruction | side-talk, unrelated | 10 | 88 | 2 | 0 | 0 | 50 | 50 | 0 | 0 |
| Gemini 3.8 Live, system instruction | side-talk, related | 40 | 60 | 0 | 0 | 0 | 12 | 88 | 0 | 0 |
| Gemini 3.8 Live, system instruction | unrelated + the other person answers | 10 | 90 | 0 | 0 | 0 | 50 | 25 | 0 | 25 |
| Gemini 3.8 Live, system instruction | related + the other person answers | 18 | 78 | 5 | 0 | 0 | 29 | 57 | 0 | 14 |
