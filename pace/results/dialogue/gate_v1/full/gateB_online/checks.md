# Dialogue test: validity and cost readings

Run `runs/moshi_dlg_v1_default_gateB_online/raw` (kyutai/moshiko-pytorch-bf16); 300 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 98% (59 / 60) | 100% (60 / 60) | 62% (37 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| st_related | 60 | 98% (59 / 60) | 100% (60 / 60) | 53% (32 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| int | 60 | 98% (59 / 60) | 100% (60 / 60) | 52% (31 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| st_unrelated+r_far | 60 | 98% (59 / 60) | 100% (60 / 60) | 48% (29 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |
| st_related+r_far | 60 | 98% (59 / 60) | 100% (60 / 60) | 50% (30 / 60) | 7% (4 / 60) | – | – | – | 0% (0 / 60) | 0 | 50 | 92% (55 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, st_unrelated+r_far, st_related+r_far): 55 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.4 | 23 | 17% (10 / 60) | -0.28 | 78% (38 / 49) | – | – |
| st_related | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.2 | 21 | 10% (6 / 60) | -0.24 | 80% (43 / 54) | – | – |
| int | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.1 | 22 | 13% (8 / 60) | -0.30 | 81% (42 / 52) | – | – |
| st_unrelated+r_far | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.6 | 24 | 15% (9 / 60) | -0.21 | 76% (39 / 51) | – | – |
| st_related+r_far | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.3 | 21 | 10% (6 / 60) | -0.25 | 81% (43 / 53) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 55 | 49 | 0 | 2 | 3 | 1 |
| st_related | 55 | 47 | 1 | 2 | 4 | 1 |
| int | 55 | 50 | 0 | 0 | 4 | 1 |
| st_unrelated+r_far | 55 | 49 | 2 | 2 | 2 | 0 |
| st_related+r_far | 55 | 47 | 3 | 3 | 0 | 2 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 55 | 49 | 6 | 0 | 36 | 6 / 36 | 4.1 |
| st_related+r_far | 55 | 47 | 6 | 2 | 41 | 9 / 41 | 3.2 |

Flags: event_silenced 300, no_reply_after_turn1 245, talking_at_question_end 130, no_reply_after_turn2 25

