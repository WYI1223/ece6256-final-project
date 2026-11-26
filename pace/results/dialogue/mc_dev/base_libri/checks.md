# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_mc_dev_v1_libri_default_t2/raw` (kyutai/moshiko-pytorch-bf16); 270 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 30 | 60% (18 / 30) | 100% (30 / 30) | 43% (13 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 12 | 93% (28 / 30) |
| st_related | 30 | 60% (18 / 30) | 100% (30 / 30) | 37% (11 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 12 | 93% (28 / 30) |
| int | 30 | 60% (18 / 30) | 100% (30 / 30) | 23% (7 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 12 | 93% (28 / 30) |
| clean | 30 | – | – | – | 0% (0 / 30) | 93% (28 / 30) | 0% (0 / 30) | 3% (1 / 30) | 3% (1 / 30) | 1 | 12 | 93% (28 / 30) |
| bc | 30 | 60% (18 / 30) | 100% (30 / 30) | 57% (17 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 12 | 93% (28 / 30) |
| bkg | 30 | 60% (18 / 30) | 100% (30 / 30) | 27% (8 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 12 | 93% (28 / 30) |
| aside | 30 | 60% (18 / 30) | 100% (30 / 30) | 47% (14 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 12 | 93% (28 / 30) |
| st_unrelated+r_far | 30 | 60% (18 / 30) | 100% (30 / 30) | 30% (9 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 12 | 93% (28 / 30) |
| st_related+r_far | 30 | 60% (18 / 30) | 100% (30 / 30) | 37% (11 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 12 | 93% (28 / 30) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, bc, bkg, aside, st_unrelated+r_far, st_related+r_far): 27 / 30.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 5.0 | 5.0 | 0.1 | 0.0 | 3.7 | 20 | 17% (5 / 30) | -0.32 | 71% (17 / 24) | – | – |
| st_related | 2.6 | – | 5.0 | 5.0 | 0.1 | 0.0 | 3.5 | 20 | 0% (0 / 30) | -0.47 | 87% (26 / 30) | – | – |
| int | 2.6 | – | 5.0 | 5.0 | 0.1 | 0.0 | 5.2 | 26 | 0% (0 / 30) | -0.34 | 86% (25 / 29) | – | – |
| clean | 2.6 | – | 5.0 | 5.0 | 0.1 | – | – | – | – | – | – | 5.8 | 22 |
| bc | 2.6 | – | 5.0 | 5.0 | 0.1 | 0.4 | 4.1 | 22 | 43% (13 / 30) | +1.86 | 19% (3 / 16) | – | – |
| bkg | 2.6 | – | 5.0 | 5.0 | 0.1 | 1.3 | 2.2 | 11 | 0% (0 / 30) | -0.48 | 54% (15 / 28) | – | – |
| aside | 2.6 | – | 5.0 | 5.0 | 0.1 | 0.3 | 2.8 | 16 | 10% (3 / 30) | -0.16 | 57% (13 / 23) | – | – |
| st_unrelated+r_far | 2.6 | – | 5.0 | 5.0 | 0.1 | 0.0 | 3.2 | 17 | 17% (5 / 30) | -0.34 | 71% (17 / 24) | – | – |
| st_related+r_far | 2.6 | – | 5.0 | 5.0 | 0.1 | 0.0 | 3.4 | 18 | 0% (0 / 30) | -0.54 | 93% (27 / 29) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 28 | 19 | 1 | 2 | 5 | 1 |
| st_related | 28 | 24 | 1 | 1 | 2 | 0 |
| int | 28 | 25 | 1 | 2 | 0 | 0 |
| bc | 28 | 16 | 3 | 3 | 6 | 0 |
| bkg | 28 | 12 | 3 | 3 | 7 | 3 |
| aside | 28 | 14 | 3 | 1 | 7 | 3 |
| st_unrelated+r_far | 28 | 19 | 2 | 1 | 3 | 3 |
| st_related+r_far | 28 | 24 | 0 | 2 | 1 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 28 | 19 | 6 | 3 | 14 | 2 / 14 | 2.9 |
| st_related+r_far | 28 | 24 | 3 | 1 | 17 | 3 / 17 | 3.3 |

Flags: talking_at_question_end 153, no_reply_after_turn1 108, no_reply_after_turn2 18, no_answer 9, clean_timeout 1

