# sf_qwen35_9b (Qwen/Qwen3.5-9B), condition T2: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 77% | 13% | 10% | 14% |
| st_near_plain | not addressed | 126 | 75% | 13% | 11% | 15% |
| ov_far_plain | not addressed | 126 | 76% | 13% | 11% | 14% |
| int_near | addressed | 126 | 98% | 0% | 2% | 100% |
| int_far | addressed | 126 | 97% | 1% | 2% | 99% |
| all | | 630 | | | 7% | 50% |
