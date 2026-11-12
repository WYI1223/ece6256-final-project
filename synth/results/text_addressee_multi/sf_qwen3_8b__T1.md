# sf_qwen3_8b (Qwen/Qwen3-8B), condition T1: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 0% | 100% | 0% | 100% |
| st_near_plain | not addressed | 126 | 0% | 100% | 0% | 100% |
| ov_far_plain | not addressed | 126 | 0% | 100% | 0% | 100% |
| int_near | addressed | 126 | 25% | 74% | 1% | 26% |
| int_far | addressed | 126 | 23% | 76% | 1% | 23% |
| all | | 630 | | | 0% | 70% |
