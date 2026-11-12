# sf_qwen35_9b (Qwen/Qwen3.5-9B), condition T1: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 53% | 14% | 33% | 21% |
| st_near_plain | not addressed | 126 | 55% | 15% | 30% | 22% |
| ov_far_plain | not addressed | 126 | 52% | 17% | 31% | 24% |
| int_near | addressed | 126 | 90% | 1% | 9% | 99% |
| int_far | addressed | 126 | 89% | 2% | 10% | 98% |
| all | | 630 | | | 22% | 58% |
