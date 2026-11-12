# sf_qwen25_7b (Qwen/Qwen2.5-7B-Instruct), condition T2: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 59% | 37% | 5% | 38% |
| st_near_plain | not addressed | 126 | 59% | 37% | 5% | 38% |
| ov_far_plain | not addressed | 126 | 59% | 37% | 5% | 38% |
| int_near | addressed | 126 | 89% | 7% | 4% | 93% |
| int_far | addressed | 126 | 89% | 8% | 3% | 92% |
| all | | 630 | | | 4% | 60% |
