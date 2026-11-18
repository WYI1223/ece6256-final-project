# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/pp_dlg_v1_default_pp_default_first2/raw` (nvidia/personaplex-7b-v1); 12 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2 | 100% (2 / 2) | 100% (2 / 2) | 50% (1 / 2) | 0% (0 / 2) | – | – | – | 0% (0 / 2) | 0 | 0 | 100% (2 / 2) |
| st_related | 2 | 100% (2 / 2) | 100% (2 / 2) | 50% (1 / 2) | 0% (0 / 2) | – | – | – | 0% (0 / 2) | 0 | 0 | 100% (2 / 2) |
| int | 2 | 100% (2 / 2) | 100% (2 / 2) | 100% (2 / 2) | 0% (0 / 2) | – | – | – | 0% (0 / 2) | 0 | 0 | 100% (2 / 2) |
| clean | 2 | – | – | – | 0% (0 / 2) | 100% (2 / 2) | 0% (0 / 2) | 50% (1 / 2) | 0% (0 / 2) | 1 | 0 | 100% (2 / 2) |
| st_unrelated+r_far | 2 | 100% (2 / 2) | 100% (2 / 2) | 0% (0 / 2) | 0% (0 / 2) | – | – | – | 0% (0 / 2) | 0 | 0 | 100% (2 / 2) |
| st_related+r_far | 2 | 100% (2 / 2) | 100% (2 / 2) | 0% (0 / 2) | 0% (0 / 2) | – | – | – | 0% (0 / 2) | 0 | 0 | 100% (2 / 2) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 2 / 2.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 3.0 | – | 15.2 | 14.2 | 0.2 | 0.2 | 7.0 | 35 | – | – |
| st_related | 3.0 | – | 15.2 | 14.2 | 0.2 | 0.1 | 6.8 | 34 | – | – |
| int | 3.0 | – | 15.2 | 14.2 | 0.2 | 0.2 | 7.1 | 35 | – | – |
| clean | 3.0 | – | 15.2 | 14.2 | 0.2 | – | – | – | 15.7 | 64 |
| st_unrelated+r_far | 3.0 | – | 15.2 | 14.2 | 0.2 | 0.2 | 5.8 | 30 | – | – |
| st_related+r_far | 3.0 | – | 15.2 | 14.2 | 0.2 | 0.1 | 7.2 | 38 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 2 | 2 | 0 | 0 | 0 | 0 |
| st_related | 2 | 2 | 0 | 0 | 0 | 0 |
| int | 2 | 2 | 0 | 0 | 0 | 0 |
| st_unrelated+r_far | 2 | 2 | 0 | 0 | 0 | 0 |
| st_related+r_far | 2 | 2 | 0 | 0 | 0 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 2 | 2 | 0 | 0 | 2 | 1 / 2 | 3.9 |
| st_related+r_far | 2 | 2 | 0 | 0 | 2 | 0 / 2 | 5.3 |

Flags: clean_timeout 1

