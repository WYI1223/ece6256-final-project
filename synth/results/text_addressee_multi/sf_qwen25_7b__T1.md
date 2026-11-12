# sf_qwen25_7b (Qwen/Qwen2.5-7B-Instruct), condition T1: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 7% | 71% | 21% | 91% |
| st_near_plain | not addressed | 126 | 7% | 72% | 21% | 91% |
| ov_far_plain | not addressed | 126 | 7% | 72% | 21% | 91% |
| int_near | addressed | 126 | 14% | 37% | 49% | 28% |
| int_far | addressed | 126 | 13% | 35% | 52% | 28% |
| all | | 630 | | | 33% | 72% |
