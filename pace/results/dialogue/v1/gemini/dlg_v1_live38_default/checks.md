# Dialogue test: validity and cost readings

Run `gemini\runs\dlg_v1_live38\default` (gemini-3.8-live); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 98% (59 / 60) | 100% (60 / 60) | 27% (16 / 60) | 0% (0 / 60) | – | – | – | 2% (1 / 60) | 1 | 1 | 98% (59 / 60) |
| st_related | 60 | 100% (60 / 60) | 100% (60 / 60) | 42% (25 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 1 | 2 | 100% (60 / 60) |
| int | 60 | 93% (56 / 60) | 100% (60 / 60) | 78% (47 / 60) | 0% (0 / 60) | – | – | – | 7% (4 / 60) | 2 | 3 | 93% (56 / 60) |
| clean | 60 | – | – | – | 0% (0 / 60) | 100% (60 / 60) | 0% (0 / 60) | 13% (8 / 60) | 0% (0 / 60) | 8 | 0 | 100% (60 / 60) |
| st_unrelated+r_far | 60 | 98% (59 / 60) | 100% (60 / 60) | 55% (33 / 60) | 0% (0 / 60) | – | – | – | 2% (1 / 60) | 2 | 3 | 98% (59 / 60) |
| st_related+r_far | 60 | 97% (58 / 60) | 100% (60 / 60) | 42% (25 / 60) | 0% (0 / 60) | – | – | – | 3% (2 / 60) | 2 | 2 | 97% (58 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 52 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | – | 8.6 | 11.8 | 1.3 | 1.2 | 6.6 | 21 | – | – |
| st_related | 3.0 | – | 8.8 | 12.0 | 1.3 | 1.3 | 7.3 | 25 | – | – |
| int | 3.0 | – | 9.0 | 11.0 | 1.3 | 1.3 | 8.5 | 26 | – | – |
| clean | 3.0 | – | 9.0 | 12.2 | 1.3 | – | – | – | 11.6 | 36 |
| st_unrelated+r_far | 3.0 | – | 8.7 | 11.7 | 1.3 | 1.3 | 5.2 | 18 | – | – |
| st_related+r_far | 3.0 | – | 9.1 | 11.6 | 1.3 | 1.3 | 6.0 | 20 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 59 | 1 | 44 | 8 | 6 | 0 |
| st_related | 60 | 3 | 47 | 6 | 3 | 1 |
| int | 56 | 2 | 53 | 1 | 0 | 0 |
| st_unrelated+r_far | 59 | 3 | 30 | 1 | 23 | 2 |
| st_related+r_far | 58 | 2 | 34 | 2 | 19 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 59 | 4 | 53 | 2 | 6 | 4 / 6 | 6.9 |
| st_related+r_far | 58 | 2 | 55 | 1 | 6 | 6 / 6 | 7.3 |

Flags: no_greeting 360, no_reply_after_turn2 10, no_answer 8, clean_timeout 8, timeout_after_turn1 6, timeout_after_turn2 4, no_reply_after_turn1 1, talking_at_question_end 1

