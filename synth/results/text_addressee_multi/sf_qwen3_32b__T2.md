# sf_qwen3_32b (Qwen/Qwen3-32B), condition T2: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 90% | 8% | 2% | 8% |
| st_near_plain | not addressed | 126 | 88% | 9% | 3% | 9% |
| ov_far_plain | not addressed | 126 | 88% | 10% | 2% | 10% |
| int_near | addressed | 126 | 100% | 0% | 0% | 100% |
| int_far | addressed | 126 | 100% | 0% | 0% | 100% |
| all | | 630 | | | 2% | 46% |
