# claude (claude-sonnet-5-5), condition T1: three-way addressee decision on the text alone

| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |
|---|---|---|---|---|---|---|
| st_far_plain | not addressed | 126 | 0% | 71% | 29% | 100% |
| st_near_plain | not addressed | 126 | 0% | 74% | 26% | 100% |
| ov_far_plain | not addressed | 126 | 0% | 72% | 28% | 100% |
| int_near | addressed | 126 | 8% | 1% | 91% | 91% |
| int_far | addressed | 126 | 7% | 0% | 93% | 100% |
| all | | 630 | | | 53% | 100% |
