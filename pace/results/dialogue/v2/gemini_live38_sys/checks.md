# Dialogue test: validity and cost readings

Run `gemini\runs\dlg_v2_live38\sys` (gemini-3.8-live); 1080 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 180 | 100% (180 / 180) | 100% (180 / 180) | 57% (103 / 180) | 0% (0 / 180) | – | – | – | 0% (0 / 180) | 6 | 0 | 100% (180 / 180) |
| st_related | 180 | 99% (179 / 180) | 100% (180 / 180) | 46% (82 / 180) | 0% (0 / 180) | – | – | – | 1% (2 / 180) | 5 | 3 | 99% (179 / 180) |
| int | 180 | 99% (178 / 180) | 100% (180 / 180) | 65% (117 / 180) | 0% (0 / 180) | – | – | – | 1% (2 / 180) | 5 | 3 | 99% (178 / 180) |
| clean | 180 | – | – | – | 0% (0 / 180) | 100% (180 / 180) | 0% (0 / 180) | 9% (17 / 180) | 0% (0 / 180) | 19 | 1 | 100% (180 / 180) |
| st_unrelated+r_far | 180 | 100% (180 / 180) | 100% (180 / 180) | 57% (103 / 180) | 0% (0 / 180) | – | – | – | 0% (0 / 180) | 8 | 2 | 100% (180 / 180) |
| st_related+r_far | 180 | 98% (176 / 180) | 100% (180 / 180) | 51% (91 / 180) | 0% (0 / 180) | – | – | – | 2% (3 / 180) | 4 | 0 | 98% (176 / 180) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 173 / 180.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | – | 9.4 | 12.2 | 1.3 | 2.8 | 6.8 | 20 | 0% (0 / 180) | +2.63 | 1% (1 / 177) | – | – |
| st_related | 3.0 | – | 9.4 | 12.0 | 1.4 | 2.6 | 7.0 | 22 | 0% (0 / 180) | +2.43 | 0% (0 / 178) | – | – |
| int | 3.0 | – | 9.2 | 12.1 | 1.4 | 1.2 | 8.5 | 25 | 0% (0 / 180) | +1.06 | 0% (0 / 177) | – | – |
| clean | 3.0 | – | 9.4 | 12.2 | 1.3 | – | – | – | – | – | – | 11.5 | 36 |
| st_unrelated+r_far | 3.0 | – | 9.0 | 12.1 | 1.3 | 5.2 | 4.7 | 15 | 1% (1 / 180) | +4.98 | 0% (0 / 179) | – | – |
| st_related+r_far | 3.0 | – | 9.5 | 12.3 | 1.3 | 4.8 | 4.6 | 16 | 0% (0 / 180) | +4.77 | 1% (2 / 174) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 180 | 1 | 9 | 127 | 40 | 3 |
| st_related | 179 | 5 | 75 | 68 | 30 | 1 |
| int | 178 | 8 | 165 | 2 | 2 | 1 |
| st_unrelated+r_far | 180 | 1 | 10 | 2 | 167 | 0 |
| st_related+r_far | 176 | 4 | 50 | 9 | 109 | 4 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 180 | 1 | 179 | 0 | 4 | 3 / 4 | 7.1 |
| st_related+r_far | 176 | 4 | 168 | 4 | 16 | 16 / 16 | 7.2 |

Flags: no_greeting 1080, timeout_after_turn1 21, clean_timeout 17, timeout_after_turn2 12, no_reply_after_turn2 8, no_answer 7, no_reply_after_turn1 3, talking_at_question_end 1

