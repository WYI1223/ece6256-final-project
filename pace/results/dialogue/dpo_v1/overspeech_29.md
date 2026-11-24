# Over-speech after the event, six-arm evaluations (design section 28)

Valid clips only (clip_checks.csv of each run). Cells are mean / median. speech_after_event_10s: seconds of Moshi speech in the 10 s after the event; words_after_event_10s: words in Moshi's text stream in those 10 s; clean_answer_words: words of the clean-arm answer (no event). "st (4 cells)" pools the four side-talk arms.

## speech_after_event_10s

| adapter | n valid (int) | int | st_unrelated | st_related | st_unrelated+r_far | st_related+r_far | st (4 cells) |
|---|---|---|---|---|---|---|---|
| sft2_nall_s0 | 49 | 3.5 / 3.4 | 2.3 / 2.2 | 2.3 / 2.2 | 2.0 / 1.5 | 2.2 / 1.8 | 2.2 / 1.9 |
| dpo_nall_s0 | 44 | 3.3 / 3.0 | 3.0 / 3.2 | 2.7 / 3.1 | 2.5 / 2.2 | 2.3 / 2.0 | 2.6 / 2.7 |
| sft2_nall_s1 | 49 | 3.2 / 3.1 | 2.7 / 2.2 | 2.9 / 3.0 | 2.7 / 2.1 | 2.4 / 1.9 | 2.7 / 2.2 |
| dpo_nall_s1 | 41 | 3.1 / 3.0 | 2.5 / 2.0 | 2.3 / 1.8 | 2.3 / 1.7 | 2.0 / 1.7 | 2.3 / 1.8 |
| dpo2_nall_s0 | 59 | 3.2 / 3.1 | 2.6 / 2.6 | 2.4 / 2.0 | 2.8 / 2.6 | 2.7 / 2.4 | 2.6 / 2.4 |
| dpo2_nall_s1 | 58 | 3.1 / 2.9 | 2.3 / 2.3 | 2.1 / 1.8 | 2.2 / 1.8 | 2.0 / 1.5 | 2.2 / 1.8 |
| sft3_nall_s0 | 52 | 3.2 / 3.1 | 2.3 / 1.7 | 2.2 / 2.2 | 2.3 / 1.9 | 2.6 / 2.6 | 2.3 / 2.0 |

## words_after_event_10s

| adapter | n valid (int) | int | st_unrelated | st_related | st_unrelated+r_far | st_related+r_far | st (4 cells) |
|---|---|---|---|---|---|---|---|
| sft2_nall_s0 | 49 | 17.9 / 17.0 | 12.3 / 11.0 | 12.3 / 10.0 | 10.8 / 8.0 | 11.6 / 9.0 | 11.8 / 10.0 |
| dpo_nall_s0 | 44 | 16.8 / 14.5 | 15.9 / 16.5 | 14.8 / 15.5 | 13.0 / 11.0 | 12.2 / 10.0 | 14.0 / 15.0 |
| sft2_nall_s1 | 49 | 16.2 / 16.0 | 14.5 / 13.0 | 15.7 / 17.0 | 15.0 / 10.0 | 12.5 / 12.0 | 14.4 / 13.0 |
| dpo_nall_s1 | 41 | 15.8 / 15.0 | 13.5 / 10.0 | 12.6 / 10.0 | 12.1 / 9.0 | 11.2 / 10.0 | 12.3 / 10.0 |
| dpo2_nall_s0 | 59 | 16.2 / 16.0 | 13.7 / 14.0 | 13.0 / 12.0 | 14.5 / 15.0 | 14.1 / 13.0 | 13.8 / 13.0 |
| dpo2_nall_s1 | 58 | 15.9 / 15.0 | 12.2 / 12.0 | 11.2 / 10.0 | 11.7 / 9.0 | 10.7 / 7.0 | 11.4 / 10.0 |
| sft3_nall_s0 | 52 | 16.2 / 16.0 | 11.9 / 9.0 | 11.5 / 10.5 | 11.8 / 10.0 | 13.9 / 12.0 | 12.3 / 10.0 |

## clean_answer_words (clean arm)

| adapter | n valid (clean) | mean / median words | clean_answer_s mean / median |
|---|---|---|---|
| sft2_nall_s0 | 51 | 21.4 / 20.0 | 5.6 / 5.4 |
| dpo_nall_s0 | 42 | 19.0 / 18.0 | 4.9 / 4.8 |
| sft2_nall_s1 | 48 | 21.5 / 21.0 | 5.5 / 5.6 |
| dpo_nall_s1 | 39 | 20.4 / 23.0 | 5.3 / 5.4 |
| dpo2_nall_s0 | 59 | 19.5 / 19.0 | 5.0 / 4.8 |
| dpo2_nall_s1 | 58 | 17.7 / 16.0 | 4.6 / 4.2 |
| sft3_nall_s0 | 49 | 19.4 / 18.0 | 5.2 / 5.0 |
