# Dialogue test: validity and cost readings

Run `runs/moshi_dlg_v1_default_gateB_ideal/raw` (kyutai/moshiko-pytorch-bf16); 300 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 98% (59 / 60) | 100% (60 / 60) | 57% (34 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| st_related | 60 | 98% (59 / 60) | 100% (60 / 60) | 50% (30 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| int | 60 | 98% (59 / 60) | 100% (60 / 60) | 48% (29 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| st_unrelated+r_far | 60 | 98% (59 / 60) | 100% (60 / 60) | 47% (28 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| st_related+r_far | 60 | 98% (59 / 60) | 100% (60 / 60) | 50% (30 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, st_unrelated+r_far, st_related+r_far): 55 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 3.6 | 18 | 33% (20 / 60) | -0.41 | 70% (28 / 40) | – | – |
| st_related | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.1 | 3.6 | 20 | 23% (14 / 60) | -0.49 | 63% (29 / 46) | – | – |
| int | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.2 | 3.6 | 20 | 25% (15 / 60) | -0.50 | 62% (28 / 45) | – | – |
| st_unrelated+r_far | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.5 | 24 | 30% (18 / 60) | -0.43 | 76% (31 / 41) | – | – |
| st_related+r_far | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.1 | 3.6 | 20 | 23% (14 / 60) | -0.63 | 67% (30 / 45) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 55 | 45 | 2 | 2 | 6 | 0 |
| st_related | 55 | 45 | 1 | 2 | 7 | 0 |
| int | 55 | 39 | 3 | 2 | 11 | 0 |
| st_unrelated+r_far | 55 | 45 | 3 | 6 | 0 | 1 |
| st_related+r_far | 55 | 45 | 5 | 2 | 2 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 55 | 45 | 9 | 1 | 33 | 1 / 33 | 3.9 |
| st_related+r_far | 55 | 45 | 9 | 1 | 34 | 8 / 34 | 3.1 |

Flags: event_silenced 300, no_reply_after_turn1 245, talking_at_question_end 130, no_reply_after_turn2 25

