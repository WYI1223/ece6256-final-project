# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_mc_dev_v1_bsd_default_t2/raw` (kyutai/moshiko-pytorch-bf16); 270 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 30 | 50% (15 / 30) | 100% (30 / 30) | 33% (10 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| st_related | 30 | 50% (15 / 30) | 100% (30 / 30) | 43% (13 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| int | 30 | 50% (15 / 30) | 100% (30 / 30) | 20% (6 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| clean | 30 | – | – | – | 7% (2 / 30) | 83% (25 / 30) | 0% (0 / 30) | 10% (3 / 30) | 7% (2 / 30) | 3 | 14 | 83% (25 / 30) |
| bc | 30 | 50% (15 / 30) | 100% (30 / 30) | 43% (13 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| bkg | 30 | 50% (15 / 30) | 100% (30 / 30) | 30% (9 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| aside | 30 | 50% (15 / 30) | 100% (30 / 30) | 33% (10 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| st_unrelated+r_far | 30 | 50% (15 / 30) | 100% (30 / 30) | 47% (14 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |
| st_related+r_far | 30 | 50% (15 / 30) | 100% (30 / 30) | 37% (11 / 30) | 7% (2 / 30) | – | – | – | 7% (2 / 30) | 0 | 14 | 77% (23 / 30) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, bc, bkg, aside, st_unrelated+r_far, st_related+r_far): 21 / 30.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 2.4 | 14 | 7% (2 / 30) | -0.47 | 78% (21 / 27) | – | – |
| st_related | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 2.9 | 14 | 0% (0 / 30) | -0.41 | 79% (22 / 28) | – | – |
| int | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 4.2 | 20 | 0% (0 / 30) | -0.30 | 97% (28 / 29) | – | – |
| clean | 2.6 | – | 5.0 | 6.0 | 0.1 | – | – | – | – | – | – | 6.0 | 22 |
| bc | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 4.2 | 22 | 30% (9 / 30) | -0.07 | 55% (11 / 20) | – | – |
| bkg | 2.6 | – | 5.0 | 6.0 | 0.1 | 2.5 | 1.9 | 10 | 0% (0 / 30) | +0.98 | 50% (11 / 22) | – | – |
| aside | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.3 | 2.8 | 16 | 0% (0 / 30) | -0.45 | 67% (18 / 27) | – | – |
| st_unrelated+r_far | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 2.7 | 14 | 7% (2 / 30) | -0.45 | 77% (20 / 26) | – | – |
| st_related+r_far | 2.6 | – | 5.0 | 6.0 | 0.1 | 0.0 | 2.6 | 14 | 0% (0 / 30) | -0.40 | 76% (22 / 29) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 23 | 15 | 2 | 3 | 2 | 1 |
| st_related | 23 | 17 | 5 | 0 | 0 | 1 |
| int | 23 | 23 | 0 | 0 | 0 | 0 |
| bc | 23 | 15 | 1 | 2 | 5 | 0 |
| bkg | 23 | 6 | 0 | 5 | 6 | 6 |
| aside | 23 | 10 | 1 | 3 | 7 | 2 |
| st_unrelated+r_far | 23 | 15 | 4 | 1 | 1 | 2 |
| st_related+r_far | 23 | 17 | 2 | 2 | 1 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 23 | 15 | 6 | 2 | 13 | 2 / 13 | 1.8 |
| st_related+r_far | 23 | 17 | 5 | 1 | 15 | 3 / 15 | 1.9 |

Flags: talking_at_question_end 135, no_reply_after_turn1 126, no_answer 18, no_reply_after_turn2 18, clean_timeout 3

