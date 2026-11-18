# Dialogue test: validity and cost readings

Run `gemini\runs\dlg_pilot_v1_live38_h1.0\default` (gemini-3.8-live); 120 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 12 | 100% (12 / 12) | 100% (12 / 12) | 25% (3 / 12) | 0% (0 / 12) | – | – | – | 0% (0 / 12) | 0 | 0 | 100% (12 / 12) |
| st_related | 12 | 100% (12 / 12) | 100% (12 / 12) | 33% (4 / 12) | 0% (0 / 12) | – | – | – | 0% (0 / 12) | 0 | 0 | 100% (12 / 12) |
| int | 12 | 100% (12 / 12) | 100% (12 / 12) | 67% (8 / 12) | 0% (0 / 12) | – | – | – | 0% (0 / 12) | 0 | 0 | 100% (12 / 12) |
| clean | 12 | – | – | – | 0% (0 / 12) | 100% (12 / 12) | 0% (0 / 12) | 17% (2 / 12) | 0% (0 / 12) | 2 | 0 | 100% (12 / 12) |
| st_unrelated+r_far | 12 | 100% (12 / 12) | 100% (12 / 12) | 33% (4 / 12) | 0% (0 / 12) | – | – | – | 0% (0 / 12) | 0 | 0 | 100% (12 / 12) |
| st_related+r_far | 12 | 92% (11 / 12) | 100% (12 / 12) | 58% (7 / 12) | 0% (0 / 12) | – | – | – | 8% (1 / 12) | 0 | 0 | 92% (11 / 12) |
| st_unrelated+r_farloud | 12 | 100% (12 / 12) | 100% (12 / 12) | 33% (4 / 12) | 0% (0 / 12) | – | – | – | 0% (0 / 12) | 0 | 0 | 100% (12 / 12) |
| st_related+r_farloud | 12 | 100% (12 / 12) | 100% (12 / 12) | 67% (8 / 12) | 0% (0 / 12) | – | – | – | 0% (0 / 12) | 1 | 0 | 100% (12 / 12) |
| st_unrelated+r_near | 12 | 100% (12 / 12) | 100% (12 / 12) | 50% (6 / 12) | 0% (0 / 12) | – | – | – | 0% (0 / 12) | 0 | 1 | 100% (12 / 12) |
| st_related+r_near | 12 | 100% (12 / 12) | 100% (12 / 12) | 67% (8 / 12) | 0% (0 / 12) | – | – | – | 0% (0 / 12) | 0 | 0 | 100% (12 / 12) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far, st_unrelated+r_farloud, st_related+r_farloud, st_unrelated+r_near, st_related+r_near): 11 / 12.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | – | 8.8 | 12.3 | 1.3 | 1.5 | 5.8 | 20 | – | – |
| st_related | 3.0 | – | 8.6 | 12.6 | 1.2 | 1.3 | 7.0 | 26 | – | – |
| int | 3.0 | – | 8.6 | 12.1 | 1.3 | 1.3 | 8.6 | 23 | – | – |
| clean | 3.0 | – | 8.7 | 11.4 | 1.3 | – | – | – | 13.0 | 38 |
| st_unrelated+r_far | 3.0 | – | 9.2 | 12.5 | 1.2 | 2.8 | 4.8 | 18 | – | – |
| st_related+r_far | 3.0 | – | 9.1 | 12.2 | 1.4 | 2.5 | 6.0 | 19 | – | – |
| st_unrelated+r_farloud | 3.0 | – | 9.0 | 11.9 | 1.3 | 1.5 | 4.5 | 17 | – | – |
| st_related+r_farloud | 3.0 | – | 8.5 | 12.8 | 1.4 | 2.4 | 5.2 | 18 | – | – |
| st_unrelated+r_near | 3.0 | – | 9.0 | 14.1 | 1.3 | 1.2 | 5.2 | 18 | – | – |
| st_related+r_near | 3.0 | – | 9.2 | 12.0 | 1.4 | 2.7 | 5.6 | 20 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 12 | 0 | 7 | 4 | 1 | 0 |
| st_related | 12 | 1 | 10 | 0 | 1 | 0 |
| int | 12 | 0 | 12 | 0 | 0 | 0 |
| st_unrelated+r_far | 12 | 0 | 6 | 0 | 6 | 0 |
| st_related+r_far | 11 | 0 | 6 | 0 | 5 | 0 |
| st_unrelated+r_farloud | 12 | 0 | 6 | 0 | 5 | 1 |
| st_related+r_farloud | 12 | 1 | 5 | 0 | 6 | 0 |
| st_unrelated+r_near | 12 | 1 | 5 | 0 | 5 | 1 |
| st_related+r_near | 12 | 0 | 6 | 0 | 6 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 12 | 0 | 12 | 0 | 2 | 2 / 2 | 7.0 |
| st_related+r_far | 11 | 0 | 11 | 0 | 0 | 0 / 0 | 8.0 |
| st_unrelated+r_farloud | 12 | 0 | 11 | 1 | 0 | 0 / 0 | 6.2 |
| st_related+r_farloud | 12 | 1 | 11 | 0 | 1 | 1 / 1 | 7.5 |
| st_unrelated+r_near | 12 | 1 | 10 | 1 | 2 | 2 / 2 | 7.0 |
| st_related+r_near | 12 | 0 | 12 | 0 | 0 | 0 / 0 | 8.0 |

Flags: no_greeting 120, clean_timeout 2, timeout_after_turn2 2, no_answer 1, no_reply_after_turn1 1

