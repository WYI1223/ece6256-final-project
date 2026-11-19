# A running "addressed to me" score from the frozen layer-16 probe, and when Moshi speaks

Test set, 180 clips (int, st_unrelated, st_related); event line 14–42 frames of 80 ms, median 26. Score at a moment = the frozen sentence-mean probe applied to the causal mean of the layer-16 states from the line's first frame to that moment. AUC: interruption against both side-talk lines, 95% bootstrap over scripts. "Above 0": share of lines the probe would call addressed to the assistant. "Speaking": a word token of Moshi's in the last 0.4 s.

| moment | AUC | interruptions above 0, % | side-talk above 0, % | Moshi speaking: int, % | st_unrelated, % | st_related, % |
|---|---|---|---|---|---|---|
| 1 s before the line | – | – | – | 70 | 70 | 70 |
| line starts | 0.51 [0.49, 0.53] | 32 | 32 | 85 | 85 | 85 |
| 25% of the line heard | 0.55 [0.51, 0.60] | 47 | 40 | 77 | 83 | 82 |
| 50% of the line heard | 0.83 [0.78, 0.89] | 78 | 22 | 62 | 72 | 63 |
| 75% of the line heard | 0.95 [0.92, 0.97] | 82 | 10 | 47 | 50 | 35 |
| 0.96 s before the end | 0.85 [0.81, 0.90] | 80 | 23 | 58 | 75 | 60 |
| 0.72 s before the end | 0.92 [0.88, 0.95] | 82 | 14 | 48 | 58 | 52 |
| 0.48 s before the end | 0.95 [0.92, 0.97] | 82 | 11 | 42 | 52 | 37 |
| 0.24 s before the end | 0.97 [0.95, 0.99] | 85 | 5 | 40 | 45 | 32 |
| line ends | 0.98 [0.96, 0.99] | 88 | 4 | 92 | 85 | 80 |
| 0.24 s after the end | 0.98 [0.96, 0.99] | 88 | 4 | 88 | 78 | 73 |
| 0.48 s after the end | 0.98 [0.96, 0.99] | 88 | 4 | 65 | 72 | 68 |
| 0.96 s after the end | 0.98 [0.96, 0.99] | 88 | 4 | 83 | 67 | 62 |

## When Moshi's next word comes

First frame with a word token after a pause of at least 0.4 s without one, searched from the line's start: a new stretch of speech. Counted relative to the line's end.

| arm | clips | never stopped for 0.4 s during the line, % | new stretch starts before the line ends, % | within 0.5 s after the end, % | later or none in the dump, % |
|---|---|---|---|---|---|
| int | 60 | 13 | 83 | 0 | 3 |
| st_unrelated | 60 | 15 | 72 | 2 | 12 |
| st_related | 60 | 7 | 83 | 0 | 10 |
