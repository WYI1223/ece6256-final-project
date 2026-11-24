# Rollout groups: within-group variation of the raw quantities (design section 30, step 0)

1768 rollouts in 442 groups (samples); a group "varies" on a column when its rollouts do not all share the value. "all equal" = every column of words_window, first_word_rel_ref, tag_label, new_stretch_status, speech_window_s is identical within the group: no learning signal from the rules on these quantities.

| class | groups | K | varies: words_window | varies: first_word_rel_ref | varies: tag_label | varies: new_stretch_status | varies: speech_window_s | all equal | median words_window | median speech_window_s |
|---|---|---|---|---|---|---|---|---|---|---|
| int | 145 | 4 | 0.96 | 0.24 | 0.14 | 0.02 | 1.00 | 0.00 | 7 | 1.36 |
| st | 147 | 4 | 0.93 | 0.72 | 0.12 | 0.09 | 0.97 | 0.01 | 6 | 1.44 |
| noans | 150 | 4 | 0.97 | 0.32 | 0.00 | 0.11 | 1.00 | 0.00 | 8 | 1.64 |

Tag token sampled at the tag frame (int / st):

| class | me | other | none |
|---|---|---|---|
| int | 0.83 | 0.01 | 0.17 |
| st | 0.00 | 0.84 | 0.16 |
