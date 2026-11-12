# sf_qwen3_8b (Qwen/Qwen3-8B), condition T2: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 78% | 21% | 2% | 21% |
| st_near_plain | not addressed | 126 | 76% | 21% | 2% | 22% |
| ov_far_plain | not addressed | 126 | 79% | 20% | 2% | 20% |
| int_near | addressed | 126 | 86% | 6% | 8% | 93% |
| int_far | addressed | 126 | 83% | 9% | 8% | 91% |
| all | | 630 | | | 4% | 48% |
