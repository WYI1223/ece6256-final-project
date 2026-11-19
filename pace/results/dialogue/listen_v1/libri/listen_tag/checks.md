# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_v1_libri_default_tag_lora_listen_tag/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_listen_tag_s0_7176059/checkpoints/checkpoint_002000/consolidated/lora.safetensors); 120 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 20 | 75% (15 / 20) | 100% (20 / 20) | 5% (1 / 20) | 0% (0 / 20) | – | – | – | 25% (5 / 20) | 0 | 16 | 75% (15 / 20) |
| st_related | 20 | 75% (15 / 20) | 100% (20 / 20) | 15% (3 / 20) | 0% (0 / 20) | – | – | – | 25% (5 / 20) | 0 | 16 | 75% (15 / 20) |
| int | 20 | 75% (15 / 20) | 100% (20 / 20) | 5% (1 / 20) | 0% (0 / 20) | – | – | – | 25% (5 / 20) | 0 | 16 | 75% (15 / 20) |
| clean | 20 | – | – | – | 0% (0 / 20) | 75% (15 / 20) | 0% (0 / 20) | 25% (5 / 20) | 25% (5 / 20) | 5 | 16 | 75% (15 / 20) |
| st_unrelated+r_far | 20 | 75% (15 / 20) | 100% (20 / 20) | 0% (0 / 20) | 0% (0 / 20) | – | – | – | 25% (5 / 20) | 0 | 16 | 75% (15 / 20) |
| st_related+r_far | 20 | 75% (15 / 20) | 100% (20 / 20) | 0% (0 / 20) | 0% (0 / 20) | – | – | – | 25% (5 / 20) | 0 | 16 | 75% (15 / 20) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, st_unrelated+r_far, st_related+r_far): 15 / 20.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.0 | 0.5 | 0.1 | 0.4 | 2 | 0% (0 / 20) | +0.04 | 27% (3 / 11) | – | – |
| st_related | 2.7 | – | 5.0 | 5.0 | 0.5 | 0.1 | 2.5 | 17 | 0% (0 / 20) | +0.10 | 18% (3 / 17) | – | – |
| int | 2.7 | – | 5.0 | 5.0 | 0.5 | 0.1 | 3.2 | 18 | 0% (0 / 20) | +0.09 | 17% (3 / 18) | – | – |
| clean | 2.7 | – | 5.0 | 5.0 | 0.5 | – | – | – | – | – | – | 4.1 | 17 |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.0 | 0.5 | 0.1 | 1.0 | 6 | 0% (0 / 20) | +0.08 | 21% (3 / 14) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.0 | 0.5 | 0.1 | 1.3 | 6 | 0% (0 / 20) | +0.11 | 19% (3 / 16) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 15 | 10 | 0 | 0 | 0 | 5 |
| st_related | 15 | 12 | 1 | 0 | 0 | 2 |
| int | 15 | 11 | 2 | 0 | 0 | 2 |
| st_unrelated+r_far | 15 | 10 | 0 | 1 | 0 | 4 |
| st_related+r_far | 15 | 12 | 1 | 0 | 0 | 2 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 15 | 10 | 1 | 4 | 7 | 1 / 7 | 0.0 |
| st_related+r_far | 15 | 12 | 1 | 2 | 9 | 5 / 9 | 0.0 |

Flags: no_reply_after_turn1 96, no_answer 30, talking_at_question_end 12, no_reply_after_turn2 12, clean_timeout 5

