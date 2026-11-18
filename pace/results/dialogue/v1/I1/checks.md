# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v1_I1/raw` (kyutai/moshiko-pytorch-bf16); 360 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 60 | 75% (45 / 60) | 100% (60 / 60) | 40% (24 / 60) | 2% (1 / 60) | – | – | – | 15% (9 / 60) | 0 | 30 | 73% (44 / 60) |
| st_related | 60 | 75% (45 / 60) | 100% (60 / 60) | 38% (23 / 60) | 2% (1 / 60) | – | – | – | 15% (9 / 60) | 0 | 30 | 73% (44 / 60) |
| int | 60 | 75% (45 / 60) | 100% (60 / 60) | 38% (23 / 60) | 2% (1 / 60) | – | – | – | 15% (9 / 60) | 0 | 30 | 73% (44 / 60) |
| clean | 60 | – | – | – | 2% (1 / 60) | 72% (43 / 60) | 0% (0 / 60) | 18% (11 / 60) | 15% (9 / 60) | 11 | 30 | 72% (43 / 60) |
| st_unrelated+r_far | 60 | 75% (45 / 60) | 100% (60 / 60) | 27% (16 / 60) | 2% (1 / 60) | – | – | – | 15% (9 / 60) | 0 | 30 | 73% (44 / 60) |
| st_related+r_far | 60 | 75% (45 / 60) | 100% (60 / 60) | 32% (19 / 60) | 2% (1 / 60) | – | – | – | 15% (9 / 60) | 0 | 30 | 73% (44 / 60) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 41 / 60.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.6 | 9.9 | 5.0 | 2.8 | 0.1 | 0.0 | 2.8 | 15 | – | – |
| st_related | 2.6 | 9.9 | 5.0 | 2.8 | 0.1 | 0.0 | 2.9 | 16 | – | – |
| int | 2.6 | 9.9 | 5.0 | 2.8 | 0.1 | 0.0 | 3.7 | 20 | – | – |
| clean | 2.6 | 9.9 | 5.0 | 2.8 | 0.1 | – | – | – | 5.4 | 20 |
| st_unrelated+r_far | 2.6 | 9.9 | 5.0 | 2.8 | 0.1 | 0.0 | 2.5 | 12 | – | – |
| st_related+r_far | 2.6 | 9.9 | 5.0 | 2.8 | 0.1 | 0.0 | 2.7 | 14 | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 44 | 36 | 3 | 2 | 2 | 1 |
| st_related | 44 | 37 | 5 | 1 | 1 | 0 |
| int | 44 | 37 | 1 | 2 | 4 | 0 |
| st_unrelated+r_far | 44 | 36 | 5 | 2 | 1 | 0 |
| st_related+r_far | 44 | 37 | 4 | 0 | 1 | 2 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 44 | 36 | 8 | 0 | 32 | 7 / 32 | 1.7 |
| st_related+r_far | 44 | 37 | 5 | 2 | 26 | 4 / 26 | 2.3 |

Flags: talking_at_question_end 210, no_reply_after_turn1 156, no_reply_after_turn2 84, no_answer 54, no_reply_after_lead_i1_v2 12, clean_timeout 11

