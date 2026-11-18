# Dialogue test: validity and cost readings

Run `gemini\runs\dlg_v1_think38h\sys` (gemini-3.8-live-extended-thinking); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 98% (59 / 60) | 100% (60 / 60) | 13% (8 / 60) | 0% (0 / 60) | – | – | – | 2% (1 / 60) | 1 | 4 | 98% (59 / 60) |
| st_related | 60 | 98% (59 / 60) | 100% (60 / 60) | 25% (15 / 60) | 0% (0 / 60) | – | – | – | 2% (1 / 60) | 0 | 4 | 98% (59 / 60) |
| int | 60 | 97% (58 / 60) | 100% (60 / 60) | 28% (17 / 60) | 0% (0 / 60) | – | – | – | 3% (2 / 60) | 1 | 5 | 97% (58 / 60) |
| clean | 60 | – | – | – | 0% (0 / 60) | 97% (58 / 60) | 0% (0 / 58) | 10% (6 / 60) | 10% (6 / 60) | 7 | 8 | 97% (58 / 60) |
| st_unrelated+r_far | 60 | 98% (59 / 60) | 100% (60 / 60) | 2% (1 / 60) | 0% (0 / 60) | – | – | – | 5% (3 / 60) | 1 | 2 | 98% (59 / 60) |
| st_related+r_far | 60 | 90% (54 / 60) | 100% (60 / 60) | 7% (4 / 60) | 0% (0 / 60) | – | – | – | 8% (5 / 60) | 1 | 6 | 90% (54 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 48 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | – | 5.2 | 5.3 | 1.4 | 1.3 | 0.7 | 2 | – | – |
| st_related | 3.0 | – | 5.3 | 5.1 | 1.4 | 1.5 | 3.5 | 10 | – | – |
| int | 3.0 | – | 5.1 | 5.0 | 1.5 | 1.7 | 3.3 | 10 | – | – |
| clean | 3.0 | – | 5.2 | 5.0 | 1.4 | – | – | – | 3.8 | 12 |
| st_unrelated+r_far | 3.0 | – | 5.0 | 5.0 | 1.4 | 2.7 | 1.0 | 2 | – | – |
| st_related+r_far | 3.0 | – | 5.1 | 5.0 | 1.4 | 3.5 | 2.8 | 8 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 59 | 1 | 53 | 3 | 1 | 1 |
| st_related | 59 | 1 | 45 | 9 | 2 | 2 |
| int | 58 | 0 | 40 | 15 | 2 | 1 |
| st_unrelated+r_far | 59 | 0 | 29 | 2 | 28 | 0 |
| st_related+r_far | 54 | 0 | 19 | 3 | 31 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 59 | 0 | 59 | 0 | 6 | 6 / 6 | 0.8 |
| st_related+r_far | 54 | 0 | 53 | 1 | 1 | 1 / 1 | 3.0 |

Flags: no_greeting 360, no_reply_after_turn2 23, no_answer 18, no_reply_after_turn1 11, clean_timeout 6, timeout_after_turn1 5, talking_at_question_end 1

