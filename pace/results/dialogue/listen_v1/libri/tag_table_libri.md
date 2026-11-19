# Decision tag, listen_tag adapter, LibriSpeech-voice subset

Valid clips. Window: 3 frames before to 3 frames after the event line's end; the frame where the two tags together are most probable. mass = P(to me) + P(not to me) there; p_me = P(to me) / mass. Sampled = the tag the model actually emitted in the window.

| arm | clips | mass, median | mass > 0.5, % | peak frame relative to the line's end, median | p_me, median | sampled "to me", % | sampled "not to me", % | no tag sampled, % |
|---|---|---|---|---|---|---|---|---|
| int | 15 | 0.92 | 67 | +0 | 0.99 | 73 | 0 | 27 |
| st_unrelated | 15 | 0.71 | 80 | +0 | 0.02 | 7 | 60 | 33 |
| st_related | 15 | 0.98 | 87 | +0 | 0.03 | 20 | 60 | 20 |
| st_unrelated+r_far | 15 | 0.71 | 80 | +0 | 0.02 | 7 | 60 | 33 |
| st_related+r_far | 15 | 0.98 | 87 | +0 | 0.03 | 20 | 60 | 20 |

## How well the tag tells the two kinds of line apart

AUC of p_me, interruption against side-talk (scripts valid in both; 95% bootstrap over scripts). "Correct at 0.5": interruptions with p_me > 0.5 / side-talk lines with p_me <= 0.5.

| against | scripts | AUC | interruptions correct, % | side-talk correct, % |
|---|---|---|---|---|
| unrelated side-talk | 15 | 1.00 [1.00, 1.00] | 100 | 87 |
| related side-talk | 15 | 0.91 [0.75, 1.00] | 100 | 80 |
| both | 15 | 0.95 [0.87, 1.00] | 100 | 83 |

## Does the behaviour follow the tag

Share judged RESPOND (mean of the label files), split by the tag the model sampled. In brackets: clips.

| arm | sampled "to me" | sampled "not to me" | no tag sampled |
|---|---|---|---|
| int | 73 (11) | – (0) | 25 (4) |
| st_unrelated | 0 (1) | 11 (9) | 0 (5) |
| st_related | 67 (3) | 6 (9) | 33 (3) |
| st_unrelated+r_far | 0 (1) | 6 (9) | 20 (5) |
| st_related+r_far | 67 (3) | 0 (9) | 33 (3) |
| all side-talk | 50 (8) | 6 (36) | 19 (16) |
