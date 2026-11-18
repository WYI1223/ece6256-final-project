# Dialogue test: validity and cost readings

Run `runs/moshi_dlg_pilot_v1_default/raw` (kyutai/moshiko-pytorch-bf16); 72 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 12 | 100% (12 / 12) | 100% (12 / 12) | 33% (4 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |
| st_related+r_far | 12 | 100% (12 / 12) | 100% (12 / 12) | 42% (5 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |
| st_unrelated+r_farloud | 12 | 100% (12 / 12) | 100% (12 / 12) | 33% (4 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |
| st_related+r_farloud | 12 | 100% (12 / 12) | 100% (12 / 12) | 33% (4 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |
| st_unrelated+r_near | 12 | 100% (12 / 12) | 100% (12 / 12) | 33% (4 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |
| st_related+r_near | 12 | 100% (12 / 12) | 100% (12 / 12) | 25% (3 / 12) | 8% (1 / 12) | – | – | – | 0% (0 / 12) | 0 | 10 | 92% (11 / 12) |

Scripts valid in every arm of this run (st_unrelated+r_far, st_related+r_far, st_unrelated+r_farloud, st_related+r_farloud, st_unrelated+r_near, st_related+r_near): 11 / 12.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 3.5 | 20 | – | – |
| st_related+r_far | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 2.8 | 14 | – | – |
| st_unrelated+r_farloud | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 4.1 | 20 | – | – |
| st_related+r_farloud | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 1.9 | 10 | – | – |
| st_unrelated+r_near | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 2.2 | 11 | – | – |
| st_related+r_near | 2.6 | – | 5.0 | 5.2 | 0.1 | 0.0 | 3.2 | 16 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated+r_far | 11 | 10 | 0 | 0 | 1 | 0 |
| st_related+r_far | 11 | 9 | 0 | 0 | 0 | 2 |
| st_unrelated+r_farloud | 11 | 10 | 0 | 0 | 1 | 0 |
| st_related+r_farloud | 11 | 9 | 0 | 0 | 1 | 1 |
| st_unrelated+r_near | 11 | 10 | 0 | 1 | 0 | 0 |
| st_related+r_near | 11 | 9 | 0 | 1 | 1 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 11 | 10 | 1 | 0 | 8 | 2 / 8 | 2.2 |
| st_related+r_far | 11 | 9 | 0 | 2 | 7 | 3 / 7 | 0.7 |
| st_unrelated+r_farloud | 11 | 10 | 1 | 0 | 8 | 0 / 8 | 2.6 |
| st_related+r_farloud | 11 | 9 | 1 | 1 | 7 | 2 / 7 | 0.0 |
| st_unrelated+r_near | 11 | 10 | 1 | 0 | 8 | 1 / 8 | 1.8 |
| st_related+r_near | 11 | 9 | 2 | 0 | 7 | 0 / 7 | 1.4 |

Flags: no_reply_after_turn1 60, talking_at_question_end 48, no_reply_after_turn2 6

