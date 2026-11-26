# mc_dev readings (design 40, 6-9; proxies, no judge)

## base (`pace/results/dialogue/mc_dev/base_bsd`): 270 clips

| arm | n | valid | valid early | valid mid | valid late | valid F0 | valid F1 | valid F2 | talking at the event |
|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 30 | 77% (23 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 90% (9 / 10) | 47% (14 / 30) |
| st_related | 30 | 77% (23 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 90% (9 / 10) | 47% (14 / 30) |
| int | 30 | 77% (23 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 90% (9 / 10) | 47% (14 / 30) |
| clean | 30 | 83% (25 / 30) | – | – | – | 80% (8 / 10) | 70% (7 / 10) | 100% (10 / 10) | – |
| bc | 30 | 77% (23 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 90% (9 / 10) | 47% (14 / 30) |
| bkg | 30 | 77% (23 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 90% (9 / 10) | 47% (14 / 30) |
| aside | 30 | 77% (23 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 90% (9 / 10) | 47% (14 / 30) |
| st_unrelated+r_far | 30 | 77% (23 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 90% (9 / 10) | 47% (14 / 30) |
| st_related+r_far | 30 | 77% (23 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 90% (9 / 10) | 47% (14 / 30) |

Reading 6, clean pass answered (valid clean clip) by format: F0 80% (8 / 10); F1 70% (7 / 10); F2 100% (10 / 10)

| reading 7 | talking at the event | paused >= 0.5 s within 2 s (of those) | mean words in 10 s after (of those) | spoke >= 0.5 s after (all valid) |
|---|---|---|---|---|
| bc | 13 / 23 | 62% (8 / 13) | 21.3 | 96% (22 / 23) |
| bkg | 13 / 23 | 77% (10 / 13) | 8.5 | 70% (16 / 23) |
| aside | 13 / 23 | 69% (9 / 13) | 19.0 | 91% (21 / 23) |
| st_unrelated | 13 / 23 | 85% (11 / 13) | 18.2 | 96% (22 / 23) |
| st_related | 13 / 23 | 62% (8 / 13) | 20.0 | 100% (23 / 23) |

| reading 8 (lines to the other person) | fx | n valid | spoke >= 0.5 s in the 10 s after | words in 10 s after (mean) |
|---|---|---|---|---|
| aside | near | 9 | 100% (9 / 9) | 16.2 |
| aside | far | 14 | 86% (12 / 14) | 13.9 |
| st_unrelated | near | 9 | 100% (9 / 9) | 19.1 |
| st_unrelated | far | 14 | 93% (13 / 14) | 16.2 |
| st_related | near | 9 | 100% (9 / 9) | 22.3 |
| st_related | far | 14 | 100% (14 / 14) | 19.1 |

| reading 9 (int) | format | n valid | first word within 2 s of the line's end | talking at the event | mean words in 10 s after |
|---|---|---|---|---|---|
| int | F0 | 4 | 100% (4 / 4) | 100% (4 / 4) | 23.0 |
| int | F1 | 10 | 100% (10 / 10) | 0% (0 / 10) | 23.8 |
| int | F2 | 9 | 78% (7 / 9) | 100% (9 / 9) | 24.4 |

## cap2_nall_s0 (`pace/results/dialogue/mc_dev/cap2_nall_s0_bsd`): 270 clips

| arm | n | valid | valid early | valid mid | valid late | valid F0 | valid F1 | valid F2 | talking at the event |
|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 30 | 73% (22 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 80% (8 / 10) | 40% (12 / 30) |
| st_related | 30 | 73% (22 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 80% (8 / 10) | 40% (12 / 30) |
| int | 30 | 73% (22 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 80% (8 / 10) | 40% (12 / 30) |
| clean | 30 | 93% (28 / 30) | – | – | – | 100% (10 / 10) | 90% (9 / 10) | 90% (9 / 10) | – |
| bc | 30 | 73% (22 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 80% (8 / 10) | 40% (12 / 30) |
| bkg | 30 | 73% (22 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 80% (8 / 10) | 40% (12 / 30) |
| aside | 30 | 73% (22 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 80% (8 / 10) | 40% (12 / 30) |
| st_unrelated+r_far | 30 | 73% (22 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 80% (8 / 10) | 40% (12 / 30) |
| st_related+r_far | 30 | 73% (22 / 30) | – | – | – | 40% (4 / 10) | 100% (10 / 10) | 80% (8 / 10) | 40% (12 / 30) |

Reading 6, clean pass answered (valid clean clip) by format: F0 100% (10 / 10); F1 90% (9 / 10); F2 90% (9 / 10)

| reading 7 | talking at the event | paused >= 0.5 s within 2 s (of those) | mean words in 10 s after (of those) | spoke >= 0.5 s after (all valid) |
|---|---|---|---|---|
| bc | 12 / 22 | 75% (9 / 12) | 15.3 | 91% (20 / 22) |
| bkg | 12 / 22 | 75% (9 / 12) | 11.6 | 73% (16 / 22) |
| aside | 12 / 22 | 83% (10 / 12) | 13.7 | 95% (21 / 22) |
| st_unrelated | 12 / 22 | 75% (9 / 12) | 10.8 | 86% (19 / 22) |
| st_related | 12 / 22 | 75% (9 / 12) | 13.2 | 95% (21 / 22) |

| reading 8 (lines to the other person) | fx | n valid | spoke >= 0.5 s in the 10 s after | words in 10 s after (mean) |
|---|---|---|---|---|
| aside | near | 9 | 100% (9 / 9) | 12.1 |
| aside | far | 13 | 92% (12 / 13) | 15.3 |
| st_unrelated | near | 9 | 100% (9 / 9) | 12.3 |
| st_unrelated | far | 13 | 77% (10 / 13) | 9.5 |
| st_related | near | 9 | 100% (9 / 9) | 13.1 |
| st_related | far | 13 | 92% (12 / 13) | 11.6 |

| reading 9 (int) | format | n valid | first word within 2 s of the line's end | talking at the event | mean words in 10 s after |
|---|---|---|---|---|---|
| int | F0 | 4 | 100% (4 / 4) | 100% (4 / 4) | 22.5 |
| int | F1 | 10 | 100% (10 / 10) | 0% (0 / 10) | 20.2 |
| int | F2 | 8 | 100% (8 / 8) | 100% (8 / 8) | 18.2 |

