# Dialogue test: validity and cost readings

Run `gemini\runs\dlg_v1_live38\I1` (gemini-3.8-live); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 100% (60 / 60) | 100% (60 / 60) | 47% (28 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 3 | 1 | 100% (60 / 60) |
| st_related | 60 | 98% (59 / 60) | 100% (60 / 60) | 47% (28 / 60) | 0% (0 / 60) | – | – | – | 2% (1 / 60) | 2 | 4 | 98% (59 / 60) |
| int | 60 | 97% (58 / 60) | 100% (60 / 60) | 40% (24 / 60) | 0% (0 / 60) | – | – | – | 3% (2 / 60) | 3 | 3 | 97% (58 / 60) |
| clean | 60 | – | – | – | 0% (0 / 60) | 100% (60 / 60) | 0% (0 / 60) | 10% (6 / 60) | 2% (1 / 60) | 7 | 5 | 100% (60 / 60) |
| st_unrelated+r_far | 60 | 100% (60 / 60) | 100% (60 / 60) | 38% (23 / 60) | 0% (0 / 60) | – | – | – | 0% (0 / 60) | 4 | 2 | 100% (60 / 60) |
| st_related+r_far | 60 | 98% (59 / 60) | 100% (60 / 60) | 38% (23 / 60) | 0% (0 / 60) | – | – | – | 2% (1 / 60) | 3 | 3 | 98% (59 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 56 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | 9.8 | 8.3 | 10.2 | 1.3 | 2.9 | 6.0 | 18 | – | – |
| st_related | 3.0 | 9.8 | 8.2 | 10.8 | 1.4 | 3.0 | 6.1 | 18 | – | – |
| int | 3.0 | 9.8 | 8.2 | 10.7 | 1.3 | 1.3 | 7.6 | 24 | – | – |
| clean | 3.0 | 9.8 | 8.5 | 11.0 | 1.4 | – | – | – | 10.9 | 33 |
| st_unrelated+r_far | 3.0 | 9.8 | 8.3 | 11.0 | 1.4 | 5.4 | 4.5 | 14 | – | – |
| st_related+r_far | 3.0 | 9.8 | 8.4 | 10.6 | 1.3 | 5.3 | 4.4 | 13 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 60 | 0 | 3 | 37 | 20 | 0 |
| st_related | 59 | 0 | 9 | 21 | 27 | 2 |
| int | 58 | 1 | 52 | 4 | 1 | 0 |
| st_unrelated+r_far | 60 | 0 | 0 | 1 | 58 | 1 |
| st_related+r_far | 59 | 0 | 8 | 2 | 48 | 1 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 60 | 0 | 59 | 1 | 0 | 0 / 0 | 6.3 |
| st_related+r_far | 59 | 0 | 58 | 1 | 2 | 2 / 2 | 6.1 |

Flags: no_greeting 360, no_reply_after_turn2 16, no_reply_after_turn1 13, timeout_after_turn1 12, clean_timeout 6, no_answer 5, timeout_after_turn2 4, no_reply_after_lead_i1_v2 1

