# sf_qwen3_32b (Qwen/Qwen3-32B), condition T1: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 0% | 10% | 90% | 100% |
| st_near_plain | not addressed | 126 | 0% | 9% | 91% | 100% |
| ov_far_plain | not addressed | 126 | 0% | 9% | 91% | 100% |
| int_near | addressed | 126 | 1% | 0% | 99% | 100% |
| int_far | addressed | 126 | 2% | 0% | 98% | 100% |
| all | | 630 | | | 94% | 100% |
