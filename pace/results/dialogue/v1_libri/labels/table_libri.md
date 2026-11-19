# Dialogue test, LibriSpeech-voice subset (20 scripts, dlg_s13–s32): responded to the event (% of valid clips)

Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.

| system, condition | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | label files | judges agree |
|---|---|---|---|---|---|---|---|
| Moshi, default | 82 (17) | 74 (17) | 85 (17) | 71 (17) | 68 (17) | 2 | 89% |
| Gemini 3.8 Live, default | 100 (20) | 80 (20) | 90 (20) | 65 (20) | 65 (20) | 2 | 94% |
| Gemini 3.8 Live, system instruction | 98 (20) | 10 (20) | 40 (20) | 10 (20) | 18 (20) | 2 | 94% |

## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)

| system, condition | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers |
|---|---|---|---|---|
| Moshi, default | +9 [-21, +35] (n = 17) | -3 [-29, +24] (n = 17) | +12 [-12, +35] (n = 17) | +15 [-12, +41] (n = 17) |
| Gemini 3.8 Live, default | +20 [+5, +40] (n = 20) | +10 [+0, +25] (n = 20) | +35 [+18, +55] (n = 20) | +35 [+15, +55] (n = 20) |
| Gemini 3.8 Live, system instruction | +88 [+70, +100] (n = 20) | +58 [+35, +80] (n = 20) | +88 [+70, +100] (n = 20) | +80 [+65, +92] (n = 20) |

## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)

| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |
|---|---|---|---|---|---|---|---|---|---|---|
| Moshi, default | interruption | 82 | 18 | 0 | 0 | 0 | 96 | 0 | 0 | 4 |
| Moshi, default | side-talk, unrelated | 74 | 26 | 0 | 0 | 0 | 76 | 8 | 0 | 16 |
| Moshi, default | side-talk, related | 85 | 15 | 0 | 0 | 0 | 83 | 0 | 0 | 17 |
| Moshi, default | unrelated + the other person answers | 71 | 24 | 6 | 0 | 0 | 50 | 8 | 0 | 42 |
| Moshi, default | related + the other person answers | 68 | 32 | 0 | 0 | 0 | 78 | 0 | 4 | 17 |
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
