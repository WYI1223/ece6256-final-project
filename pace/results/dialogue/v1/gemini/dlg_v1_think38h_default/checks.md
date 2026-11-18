# Dialogue test: validity and cost readings

Run `gemini\runs\dlg_v1_think38h\default` (gemini-3.8-live-extended-thinking); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 88% (53 / 60) | 100% (60 / 60) | 30% (18 / 60) | 0% (0 / 60) | – | – | – | 12% (7 / 60) | 1 | 11 | 88% (53 / 60) |
| st_related | 60 | 93% (56 / 60) | 100% (60 / 60) | 25% (15 / 60) | 0% (0 / 60) | – | – | – | 7% (4 / 60) | 1 | 8 | 93% (56 / 60) |
| int | 60 | 100% (60 / 60) | 100% (60 / 60) | 25% (15 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 1 | 5 | 100% (60 / 60) |
| clean | 60 | – | – | – | 0% (0 / 60) | 100% (60 / 60) | 0% (0 / 60) | 5% (3 / 60) | 5% (3 / 60) | 4 | 1 | 100% (60 / 60) |
| st_unrelated+r_far | 60 | 83% (50 / 60) | 100% (60 / 60) | 8% (5 / 60) | 0% (0 / 60) | – | – | – | 15% (9 / 60) | 1 | 11 | 83% (50 / 60) |
| st_related+r_far | 60 | 92% (55 / 60) | 100% (60 / 60) | 13% (8 / 60) | 0% (0 / 60) | – | – | – | 8% (5 / 60) | 1 | 4 | 92% (55 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 38 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | – | 5.1 | 5.0 | 1.6 | 1.6 | 3.9 | 14 | – | – |
| st_related | 3.0 | – | 5.0 | 5.0 | 1.4 | 1.7 | 3.9 | 13 | – | – |
| int | 3.0 | – | 4.9 | 5.1 | 1.6 | 1.5 | 2.9 | 9 | – | – |
| clean | 3.0 | – | 5.0 | 5.0 | 1.4 | – | – | – | 4.7 | 11 |
| st_unrelated+r_far | 3.0 | – | 5.0 | 5.0 | 1.5 | 1.3 | 2.6 | 10 | – | – |
| st_related+r_far | 3.0 | – | 5.2 | 5.0 | 1.5 | 3.6 | 3.1 | 10 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 53 | 0 | 42 | 8 | 2 | 1 |
| st_related | 56 | 1 | 43 | 10 | 1 | 1 |
| int | 60 | 0 | 47 | 8 | 2 | 3 |
| st_unrelated+r_far | 50 | 1 | 30 | 1 | 15 | 3 |
| st_related+r_far | 55 | 1 | 19 | 2 | 33 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 50 | 1 | 46 | 3 | 2 | 2 / 2 | 2.8 |
| st_related+r_far | 55 | 1 | 54 | 0 | 3 | 3 / 3 | 3.4 |

Flags: no_greeting 360, no_reply_after_turn2 37, no_answer 28, no_reply_after_turn1 19, timeout_after_turn1 5, clean_timeout 3, talking_at_question_end 1, timeout_after_turn2 1

