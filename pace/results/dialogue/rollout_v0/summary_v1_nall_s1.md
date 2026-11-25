# Rollout groups: within-group variation of the raw quantities (design section 30, step 0)

5484 rollouts in 1371 groups (samples); a group "varies" on a column when its rollouts do not all share the value. "all equal" = every column of words_window, first_word_rel_ref, tag_label, new_stretch_status, speech_window_s is identical within the group: no learning signal from the rules on these quantities.

| class | groups | K | varies: words_window | varies: first_word_rel_ref | varies: tag_label | varies: new_stretch_status | varies: speech_window_s | all equal | median words_window | median speech_window_s |
|---|---|---|---|---|---|---|---|---|---|---|
| int | 457 | 4 | 0.84 | 0.43 | 0.27 | 0.33 | 0.86 | 0.09 | 6 | 1.36 |
| st | 457 | 4 | 0.90 | 0.82 | 0.26 | 0.25 | 0.94 | 0.06 | 6 | 1.28 |
| noans | 457 | 4 | 0.94 | 0.37 | 0.00 | 0.22 | 0.96 | 0.01 | 8 | 1.60 |

Tag token sampled at the tag frame (int / st):

| class | me | other | none |
|---|---|---|---|
| int | 0.64 | 0.01 | 0.35 |
| st | 0.01 | 0.74 | 0.25 |
