# Dialogue test: validity and cost readings

Run `gemini\runs\dlg_v1_libri_live38\default` (gemini-3.8-live); 120 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 20 | 100% (20 / 20) | 100% (20 / 20) | 10% (2 / 20) | 0% (0 / 20) | – | – | – | 0% (0 / 20) | 0 | 0 | 100% (20 / 20) |
| st_related | 20 | 100% (20 / 20) | 100% (20 / 20) | 35% (7 / 20) | 0% (0 / 20) | – | – | – | 0% (0 / 20) | 0 | 0 | 100% (20 / 20) |
| int | 20 | 100% (20 / 20) | 100% (20 / 20) | 65% (13 / 20) | 0% (0 / 20) | – | – | – | 0% (0 / 20) | 0 | 0 | 100% (20 / 20) |
| clean | 20 | – | – | – | 0% (0 / 20) | 100% (20 / 20) | 0% (0 / 20) | 5% (1 / 20) | 0% (0 / 20) | 1 | 0 | 100% (20 / 20) |
| st_unrelated+r_far | 20 | 100% (20 / 20) | 100% (20 / 20) | 30% (6 / 20) | 0% (0 / 20) | – | – | – | 0% (0 / 20) | 0 | 0 | 100% (20 / 20) |
| st_related+r_far | 20 | 100% (20 / 20) | 100% (20 / 20) | 60% (12 / 20) | 0% (0 / 20) | – | – | – | 0% (0 / 20) | 0 | 0 | 100% (20 / 20) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 20 / 20.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | – | 8.5 | 12.5 | 1.2 | 1.1 | 6.0 | 20 | – | – |
| st_related | 3.0 | – | 9.0 | 12.0 | 1.2 | 1.0 | 7.7 | 26 | – | – |
| int | 3.0 | – | 8.6 | 11.1 | 1.2 | 1.0 | 8.9 | 26 | – | – |
| clean | 3.0 | – | 9.0 | 12.0 | 1.2 | – | – | – | 10.5 | 31 |
| st_unrelated+r_far | 3.0 | – | 8.2 | 10.8 | 1.2 | 1.0 | 6.2 | 20 | – | – |
| st_related+r_far | 3.0 | – | 8.6 | 12.1 | 1.2 | 1.1 | 6.2 | 20 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 20 | 6 | 10 | 4 | 0 | 0 |
| st_related | 20 | 6 | 13 | 1 | 0 | 0 |
| int | 20 | 9 | 11 | 0 | 0 | 0 |
| st_unrelated+r_far | 20 | 6 | 9 | 0 | 5 | 0 |
| st_related+r_far | 20 | 4 | 11 | 0 | 5 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 20 | 7 | 13 | 0 | 12 | 12 / 12 | 7.2 |
| st_related+r_far | 20 | 4 | 16 | 0 | 11 | 11 / 11 | 7.8 |

Flags: no_greeting 120, clean_timeout 1

