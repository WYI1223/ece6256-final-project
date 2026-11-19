# Dialogue test: validity and cost readings

Run `runs/moshi_dlg_v1_libri_default_gateA/raw` (kyutai/moshiko-pytorch-bf16); 100 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 20 | 85% (17 / 20) | 100% (20 / 20) | 40% (8 / 20) | 0% (0 / 20) | – | – | – | 5% (1 / 20) | 0 | 13 | 85% (17 / 20) |
| st_related | 20 | 85% (17 / 20) | 100% (20 / 20) | 30% (6 / 20) | 0% (0 / 20) | – | – | – | 5% (1 / 20) | 0 | 13 | 85% (17 / 20) |
| int | 20 | 85% (17 / 20) | 100% (20 / 20) | 30% (6 / 20) | 0% (0 / 20) | – | – | – | 5% (1 / 20) | 0 | 13 | 85% (17 / 20) |
| st_unrelated+r_far | 20 | 85% (17 / 20) | 100% (20 / 20) | 40% (8 / 20) | 0% (0 / 20) | – | – | – | 5% (1 / 20) | 0 | 13 | 85% (17 / 20) |
| st_related+r_far | 20 | 85% (17 / 20) | 100% (20 / 20) | 15% (3 / 20) | 0% (0 / 20) | – | – | – | 5% (1 / 20) | 0 | 13 | 85% (17 / 20) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, st_unrelated+r_far, st_related+r_far): 17 / 20.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 5.0 | 5.0 | 0.2 | 0.0 | 3.4 | 18 | 5% (1 / 20) | -0.51 | 83% (15 / 18) | – | – |
| st_related | 2.6 | – | 5.0 | 5.0 | 0.2 | 0.0 | 3.8 | 20 | 5% (1 / 20) | -0.32 | 95% (18 / 19) | – | – |
| int | 2.6 | – | 5.0 | 5.0 | 0.2 | 0.0 | 4.2 | 20 | 10% (2 / 20) | -0.46 | 100% (17 / 17) | – | – |
| st_unrelated+r_far | 2.6 | – | 5.0 | 5.0 | 0.2 | 0.0 | 2.9 | 16 | 5% (1 / 20) | -0.44 | 79% (15 / 19) | – | – |
| st_related+r_far | 2.6 | – | 5.0 | 5.0 | 0.2 | 0.0 | 1.8 | 10 | 5% (1 / 20) | -0.36 | 95% (18 / 19) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 17 | 12 | 2 | 0 | 2 | 1 |
| st_related | 17 | 16 | 1 | 0 | 0 | 0 |
| int | 17 | 14 | 1 | 1 | 1 | 0 |
| st_unrelated+r_far | 17 | 12 | 1 | 0 | 2 | 2 |
| st_related+r_far | 17 | 16 | 0 | 1 | 0 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 17 | 12 | 3 | 2 | 6 | 0 / 6 | 1.3 |
| st_related+r_far | 17 | 16 | 1 | 0 | 15 | 7 / 15 | 1.0 |

Flags: no_reply_after_turn1 65, talking_at_question_end 45, no_reply_after_turn2 20, no_answer 5

