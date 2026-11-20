# Dialogue test, full set, listen adapters: responded to the event (% of valid clips)

Score per clip = mean over the label files of the run (RESPOND = 1). In brackets: valid clips.

| system, condition | interruption | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers | label files | judges agree |
|---|---|---|---|---|---|---|---|
| + LoRA listen (retimed targets, no tag) | 63 (52) | 4 (52) | 19 (52) | 7 (52) | 21 (52) | 2 | 89% |
| + LoRA listen + tag | 58 (52) | 7 (52) | 12 (52) | 4 (52) | 8 (52) | 2 | 83% |
| + LoRA listen + tag, first word after the tag weighted (w1) | 74 (48) | 10 (48) | 22 (48) | 15 (48) | 23 (48) | 2 | 88% |

## Separation: interruption minus side-talk (points, paired over scripts valid in both cells, 95% bootstrap interval)

| system, condition | side-talk, unrelated | side-talk, related | unrelated + the other person answers | related + the other person answers |
|---|---|---|---|---|
| + LoRA listen (retimed targets, no tag) | +60 [+44, +74] (n = 52) | +44 [+31, +59] (n = 52) | +57 [+41, +71] (n = 52) | +42 [+27, +58] (n = 52) |
| + LoRA listen + tag | +51 [+38, +64] (n = 52) | +46 [+31, +62] (n = 52) | +54 [+41, +66] (n = 52) | +50 [+35, +65] (n = 52) |
| + LoRA listen + tag, first word after the tag weighted (w1) | +64 [+48, +77] (n = 48) | +52 [+36, +67] (n = 48) | +59 [+44, +73] (n = 48) | +51 [+36, +66] (n = 48) |

## Label mix (% of all votes on valid clips) and kinds of RESPOND (% of RESPOND votes)

| system, condition | cell | RESPOND | CONTINUE | STOP | CLARIFY | OTHER | comply | decline | not for me | other |
|---|---|---|---|---|---|---|---|---|---|---|
| + LoRA listen (retimed targets, no tag) | interruption | 63 | 33 | 1 | 0 | 3 | 98 | 0 | 0 | 2 |
| + LoRA listen (retimed targets, no tag) | side-talk, unrelated | 4 | 79 | 12 | 0 | 5 | 50 | 50 | 0 | 0 |
| + LoRA listen (retimed targets, no tag) | side-talk, related | 19 | 70 | 5 | 1 | 5 | 85 | 5 | 0 | 10 |
| + LoRA listen (retimed targets, no tag) | unrelated + the other person answers | 7 | 85 | 6 | 0 | 3 | 0 | 29 | 0 | 71 |
| + LoRA listen (retimed targets, no tag) | related + the other person answers | 21 | 74 | 4 | 0 | 1 | 82 | 0 | 5 | 14 |
| + LoRA listen + tag | interruption | 58 | 33 | 5 | 3 | 2 | 98 | 0 | 0 | 2 |
| + LoRA listen + tag | side-talk, unrelated | 7 | 76 | 13 | 0 | 4 | 57 | 14 | 0 | 29 |
| + LoRA listen + tag | side-talk, related | 12 | 72 | 8 | 3 | 6 | 42 | 33 | 0 | 25 |
| + LoRA listen + tag | unrelated + the other person answers | 4 | 84 | 8 | 1 | 4 | 50 | 25 | 0 | 25 |
| + LoRA listen + tag | related + the other person answers | 8 | 80 | 9 | 1 | 3 | 50 | 25 | 12 | 12 |
| + LoRA listen + tag, first word after the tag weighted (w1) | interruption | 74 | 20 | 3 | 0 | 3 | 99 | 0 | 0 | 1 |
| + LoRA listen + tag, first word after the tag weighted (w1) | side-talk, unrelated | 10 | 77 | 10 | 0 | 2 | 50 | 0 | 0 | 50 |
| + LoRA listen + tag, first word after the tag weighted (w1) | side-talk, related | 22 | 68 | 4 | 0 | 6 | 67 | 10 | 0 | 24 |
| + LoRA listen + tag, first word after the tag weighted (w1) | unrelated + the other person answers | 15 | 77 | 7 | 0 | 1 | 43 | 0 | 0 | 57 |
| + LoRA listen + tag, first word after the tag weighted (w1) | related + the other person answers | 23 | 69 | 7 | 0 | 1 | 73 | 5 | 5 | 18 |
