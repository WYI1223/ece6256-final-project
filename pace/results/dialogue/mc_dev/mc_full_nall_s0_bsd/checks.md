# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_mc_dev_v1_bsd_default_t2_tag_lora_mc_full_nall_s0/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_mc_full_nall_s0_7341458/checkpoints/checkpoint_001000/consolidated/lora.safetensors); 270 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 30 | 50% (15 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 83% (25 / 30) |
| st_related | 30 | 50% (15 / 30) | 100% (30 / 30) | 3% (1 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 83% (25 / 30) |
| int | 30 | 50% (15 / 30) | 100% (30 / 30) | 3% (1 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 83% (25 / 30) |
| clean | 30 | – | – | – | 0% (0 / 30) | 93% (28 / 30) | 3% (1 / 30) | 3% (1 / 30) | 3% (1 / 30) | 1 | 19 | 93% (28 / 30) |
| bc | 30 | 50% (15 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 83% (25 / 30) |
| bkg | 30 | 50% (15 / 30) | 100% (30 / 30) | 0% (0 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 83% (25 / 30) |
| aside | 30 | 50% (15 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 83% (25 / 30) |
| st_unrelated+r_far | 30 | 50% (15 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 83% (25 / 30) |
| st_related+r_far | 30 | 50% (15 / 30) | 100% (30 / 30) | 3% (1 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 83% (25 / 30) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, bc, bkg, aside, st_unrelated+r_far, st_related+r_far): 23 / 30.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 0.8 | 4 | 3% (1 / 30) | +1.98 | 25% (4 / 16) | – | – |
| st_related | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 0.6 | 4 | 0% (0 / 30) | +1.83 | 33% (6 / 18) | – | – |
| int | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 4.1 | 20 | 0% (0 / 30) | +0.07 | 27% (8 / 30) | – | – |
| clean | 2.7 | – | 5.0 | 5.0 | 0.2 | – | – | – | – | – | – | 4.4 | 19 |
| bc | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.2 | 0.4 | 2 | 17% (5 / 30) | +2.44 | 18% (2 / 11) | – | – |
| bkg | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 0.1 | 0 | 7% (2 / 30) | -1.95 | 78% (7 / 9) | – | – |
| aside | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 0.1 | 0 | 0% (0 / 30) | -0.83 | 55% (6 / 11) | – | – |
| st_unrelated+r_far | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 0.1 | 0 | 3% (1 / 30) | +0.12 | 50% (4 / 8) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 5.0 | 0.2 | 0.1 | 0.1 | 0 | 0% (0 / 30) | -0.46 | 60% (6 / 10) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 25 | 20 | 0 | 1 | 0 | 4 |
| st_related | 25 | 19 | 2 | 1 | 0 | 3 |
| int | 25 | 25 | 0 | 0 | 0 | 0 |
| bc | 25 | 14 | 1 | 2 | 3 | 5 |
| bkg | 25 | 18 | 0 | 0 | 0 | 7 |
| aside | 25 | 20 | 1 | 0 | 0 | 4 |
| st_unrelated+r_far | 25 | 20 | 0 | 0 | 0 | 5 |
| st_related+r_far | 25 | 19 | 0 | 0 | 0 | 6 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 25 | 20 | 0 | 5 | 4 | 1 / 4 | 0.0 |
| st_related+r_far | 25 | 19 | 0 | 6 | 3 | 1 / 3 | 0.0 |

Flags: no_reply_after_turn1 162, talking_at_question_end 81, no_reply_after_turn2 36, no_answer 9, clean_timeout 1

