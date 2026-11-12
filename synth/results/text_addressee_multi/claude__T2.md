# claude (claude-sonnet-5-5), condition T2: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 83% | 2% | 15% | 3% |
| st_near_plain | not addressed | 126 | 84% | 0% | 16% | 0% |
| ov_far_plain | not addressed | 126 | 83% | 1% | 17% | 1% |
| int_near | addressed | 126 | 100% | 0% | 0% | 100% |
| int_far | addressed | 126 | 100% | 0% | 0% | 100% |
| all | | 630 | | | 10% | 45% |
