# Dialogue test, LibriSpeech-voice subset, listen adapters: responded to the event (% of valid clips)

Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.

| system, condition | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | label files | judges agree |
|---|---|---|---|---|---|---|---|
| + LoRA listen (retimed targets, no tag) | 65 (17) | 0 (17) | 18 (17) | 0 (17) | 24 (17) | 2 | 89% |
| + LoRA listen + tag | 60 (15) | 7 (15) | 23 (15) | 10 (15) | 20 (15) | 2 | 81% |

## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)

| system, condition | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers |
|---|---|---|---|---|
| + LoRA listen (retimed targets, no tag) | +65 [+41, +88] (n = 17) | +47 [+18, +76] (n = 17) | +65 [+41, +88] (n = 17) | +41 [+12, +71] (n = 17) |
| + LoRA listen + tag | +53 [+30, +77] (n = 15) | +37 [+0, +67] (n = 15) | +50 [+27, +73] (n = 15) | +40 [+3, +73] (n = 15) |

## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)

| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |
|---|---|---|---|---|---|---|---|---|---|---|
| + LoRA listen (retimed targets, no tag) | interruption | 65 | 35 | 0 | 0 | 0 | 91 | 0 | 0 | 9 |
| + LoRA listen (retimed targets, no tag) | side-talk, unrelated | 0 | 82 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| + LoRA listen (retimed targets, no tag) | side-talk, related | 18 | 71 | 9 | 0 | 3 | 100 | 0 | 0 | 0 |
| + LoRA listen (retimed targets, no tag) | unrelated + the other person answers | 0 | 82 | 15 | 0 | 3 | 0 | 0 | 0 | 0 |
| + LoRA listen (retimed targets, no tag) | related + the other person answers | 24 | 68 | 6 | 0 | 3 | 88 | 0 | 0 | 12 |
| + LoRA listen + tag | interruption | 60 | 30 | 7 | 0 | 3 | 72 | 11 | 0 | 17 |
| + LoRA listen + tag | side-talk, unrelated | 7 | 53 | 37 | 0 | 3 | 100 | 0 | 0 | 0 |
| + LoRA listen + tag | side-talk, related | 23 | 50 | 20 | 3 | 3 | 57 | 29 | 0 | 14 |
| + LoRA listen + tag | unrelated + the other person answers | 10 | 53 | 33 | 0 | 3 | 0 | 0 | 0 | 100 |
| + LoRA listen + tag | related + the other person answers | 20 | 50 | 27 | 0 | 3 | 50 | 33 | 0 | 17 |
