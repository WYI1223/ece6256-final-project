# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v2_default/raw` (kyutai/moshiko-pytorch-bf16); 1080 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 180 | 90% (162 / 180) | 100% (180 / 180) | 28% (51 / 180) | 4% (7 / 180) | – | – | – | 2% (4 / 180) | 0 | 133 | 86% (155 / 180) |
| st_related | 180 | 90% (162 / 180) | 100% (180 / 180) | 30% (54 / 180) | 4% (7 / 180) | – | – | – | 2% (4 / 180) | 0 | 133 | 86% (155 / 180) |
| int | 180 | 90% (162 / 180) | 100% (180 / 180) | 36% (64 / 180) | 4% (7 / 180) | – | – | – | 2% (4 / 180) | 0 | 133 | 86% (155 / 180) |
| clean | 180 | – | – | – | 4% (7 / 180) | 90% (162 / 180) | 0% (0 / 180) | 3% (5 / 180) | 2% (4 / 180) | 5 | 133 | 90% (162 / 180) |
| st_unrelated+r_far | 180 | 90% (162 / 180) | 100% (180 / 180) | 24% (44 / 180) | 4% (7 / 180) | – | – | – | 2% (4 / 180) | 0 | 133 | 86% (155 / 180) |
| st_related+r_far | 180 | 90% (162 / 180) | 100% (180 / 180) | 30% (54 / 180) | 4% (7 / 180) | – | – | – | 2% (4 / 180) | 0 | 133 | 86% (155 / 180) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 151 / 180.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 3.0 | 15 | 11% (19 / 180) | -0.18 | 71% (112 / 157) | – | – |
| st_related | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 3.3 | 17 | 11% (19 / 180) | -0.20 | 74% (115 / 156) | – | – |
| int | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.3 | 22 | 4% (7 / 180) | -0.23 | 80% (136 / 170) | – | – |
| clean | 2.6 | – | 5.0 | 5.2 | 0.1 | – | – | – | – | – | – | 6.1 | 23 |
| st_unrelated+r_far | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 2.1 | 11 | 11% (20 / 180) | -0.21 | 77% (116 / 150) | – | – |
| st_related+r_far | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 2.2 | 11 | 11% (19 / 180) | -0.20 | 78% (120 / 153) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 155 | 124 | 10 | 9 | 10 | 2 |
| st_related | 155 | 130 | 6 | 8 | 9 | 2 |
| int | 155 | 134 | 11 | 6 | 4 | 0 |
| st_unrelated+r_far | 155 | 124 | 9 | 9 | 4 | 9 |
| st_related+r_far | 155 | 130 | 10 | 5 | 3 | 7 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 155 | 124 | 22 | 9 | 105 | 40 / 105 | 1.0 |
| st_related+r_far | 155 | 130 | 18 | 7 | 111 | 34 / 111 | 1.2 |

Flags: no_reply_after_turn1 792, talking_at_question_end 588, no_reply_after_turn2 132, no_answer 24, clean_timeout 5

