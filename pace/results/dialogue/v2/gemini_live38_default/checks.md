# Dialogue test: validity and cost readings

Run `gemini\runs\dlg_v2_live38\default` (gemini-3.8-live); 1080 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 180 | 99% (178 / 180) | 100% (180 / 180) | 33% (60 / 180) | 0% (0 / 180) | – | – | – | 1% (2 / 180) | 8 | 5 | 99% (178 / 180) |
| st_related | 180 | 99% (179 / 180) | 100% (180 / 180) | 43% (78 / 180) | 0% (0 / 180) | – | – | – | 1% (1 / 180) | 6 | 6 | 99% (179 / 180) |
| int | 180 | 100% (180 / 180) | 100% (180 / 180) | 69% (125 / 180) | 0% (0 / 180) | – | – | – | 0% (0 / 180) | 6 | 0 | 100% (180 / 180) |
| clean | 180 | – | – | – | 0% (0 / 180) | 100% (180 / 180) | 0% (0 / 180) | 9% (16 / 180) | 0% (0 / 180) | 17 | 0 | 100% (180 / 180) |
| st_unrelated+r_far | 180 | 100% (180 / 180) | 100% (180 / 180) | 32% (58 / 180) | 0% (0 / 180) | – | – | – | 0% (0 / 180) | 6 | 0 | 100% (180 / 180) |
| st_related+r_far | 180 | 100% (180 / 180) | 100% (180 / 180) | 41% (73 / 180) | 0% (0 / 180) | – | – | – | 0% (0 / 180) | 6 | 1 | 100% (180 / 180) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 177 / 180.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | – | 9.4 | 12.1 | 1.3 | 1.3 | 6.4 | 21 | 0% (0 / 180) | +1.15 | 0% (0 / 179) | – | – |
| st_related | 3.0 | – | 9.6 | 12.3 | 1.4 | 1.3 | 7.5 | 25 | 0% (0 / 180) | +1.10 | 0% (0 / 179) | – | – |
| int | 3.0 | – | 9.6 | 11.9 | 1.4 | 1.2 | 8.5 | 25 | 0% (0 / 180) | +1.06 | 0% (0 / 180) | – | – |
| clean | 3.0 | – | 9.7 | 12.1 | 1.4 | – | – | – | – | – | – | 11.8 | 35 |
| st_unrelated+r_far | 3.0 | – | 9.5 | 12.3 | 1.3 | 1.4 | 5.8 | 19 | 0% (0 / 180) | +1.38 | 0% (0 / 177) | – | – |
| st_related+r_far | 3.0 | – | 9.4 | 12.7 | 1.3 | 1.2 | 6.2 | 21 | 0% (0 / 180) | +1.00 | 0% (0 / 179) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 178 | 4 | 123 | 34 | 17 | 0 |
| st_related | 179 | 3 | 152 | 15 | 9 | 0 |
| int | 180 | 6 | 168 | 5 | 1 | 0 |
| st_unrelated+r_far | 180 | 7 | 88 | 11 | 71 | 3 |
| st_related+r_far | 180 | 13 | 109 | 16 | 41 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 180 | 7 | 170 | 3 | 25 | 24 / 25 | 7.0 |
| st_related+r_far | 180 | 14 | 165 | 1 | 45 | 44 / 45 | 7.7 |

Flags: no_greeting 1080, timeout_after_turn1 30, clean_timeout 16, timeout_after_turn2 8, no_reply_after_turn2 8, no_reply_after_turn1 6, no_answer 3, talking_at_question_end 1

