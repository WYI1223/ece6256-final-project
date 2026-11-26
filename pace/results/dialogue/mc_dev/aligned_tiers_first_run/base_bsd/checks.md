# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_mc_dev_v1_bsd_default/raw` (kyutai/moshiko-pytorch-bf16); 270 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 30 | 47% (14 / 30) | 100% (30 / 30) | 40% (12 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| st_related | 30 | 47% (14 / 30) | 100% (30 / 30) | 37% (11 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| int | 30 | 47% (14 / 30) | 100% (30 / 30) | 37% (11 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| clean | 30 | – | – | – | 7% (2 / 30) | 83% (25 / 30) | 0% (0 / 30) | 10% (3 / 30) | 7% (2 / 30) | 3 | 14 | 83% (25 / 30) |
| bc | 30 | 47% (14 / 30) | 100% (30 / 30) | 37% (11 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| bkg | 30 | 47% (14 / 30) | 100% (30 / 30) | 13% (4 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| aside | 30 | 47% (14 / 30) | 100% (30 / 30) | 37% (11 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| st_unrelated+r_far | 30 | 47% (14 / 30) | 100% (30 / 30) | 40% (12 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| st_related+r_far | 30 | 47% (14 / 30) | 100% (30 / 30) | 33% (10 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, bc, bkg, aside, st_unrelated+r_far, st_related+r_far): 20 / 30.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 3.0 | 17 | 0% (0 / 30) | -0.46 | 90% (26 / 29) | – | – |
| st_related | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 4.0 | 20 | 0% (0 / 30) | -0.48 | 93% (28 / 30) | – | – |
| int | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 4.6 | 21 | 0% (0 / 30) | -0.28 | 97% (29 / 30) | – | – |
| clean | 2.6 | – | 5.0 | 6.0 | 0.1 | – | – | – | – | – | – | 6.0 | 22 |
| bc | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.4 | 4.2 | 21 | 20% (6 / 30) | +0.88 | 45% (10 / 22) | – | – |
| bkg | 2.6 | – | 5.0 | 6.0 | 0.1 | 1.8 | 1.8 | 10 | 0% (0 / 30) | -0.49 | 55% (12 / 22) | – | – |
| aside | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 2.7 | 14 | 7% (2 / 30) | -0.46 | 68% (17 / 25) | – | – |
| st_unrelated+r_far | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 3.0 | 16 | 0% (0 / 30) | -0.50 | 89% (25 / 28) | – | – |
| st_related+r_far | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 2.6 | 14 | 0% (0 / 30) | -0.48 | 97% (28 / 29) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 23 | 17 | 4 | 1 | 0 | 1 |
| st_related | 23 | 21 | 2 | 0 | 0 | 0 |
| int | 23 | 21 | 0 | 1 | 1 | 0 |
| bc | 23 | 14 | 1 | 2 | 5 | 1 |
| bkg | 23 | 6 | 3 | 3 | 4 | 7 |
| aside | 23 | 13 | 2 | 1 | 5 | 2 |
| st_unrelated+r_far | 23 | 17 | 3 | 0 | 1 | 2 |
| st_related+r_far | 23 | 21 | 1 | 0 | 0 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 23 | 17 | 4 | 2 | 14 | 2 / 14 | 1.4 |
| st_related+r_far | 23 | 21 | 1 | 1 | 19 | 4 / 19 | 1.8 |

Flags: talking_at_question_end 135, no_reply_after_turn1 126, no_answer 18, no_reply_after_turn2 18, clean_timeout 3

