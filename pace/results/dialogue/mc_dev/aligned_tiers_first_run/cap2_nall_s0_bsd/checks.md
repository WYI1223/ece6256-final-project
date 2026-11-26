# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_mc_dev_v1_bsd_default_tag_lora_cap2_nall_s0/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_cap2_nall_s0_7298995/checkpoints/checkpoint_001000/consolidated/lora.safetensors); 270 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 30 | 40% (12 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 73% (22 / 30) |
| st_related | 30 | 40% (12 / 30) | 100% (30 / 30) | 13% (4 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 73% (22 / 30) |
| int | 30 | 40% (12 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 73% (22 / 30) |
| clean | 30 | – | – | – | 0% (0 / 30) | 93% (28 / 30) | 0% (0 / 30) | 3% (1 / 30) | 3% (1 / 30) | 1 | 19 | 93% (28 / 30) |
| bc | 30 | 40% (12 / 30) | 100% (30 / 30) | 10% (3 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 73% (22 / 30) |
| bkg | 30 | 40% (12 / 30) | 100% (30 / 30) | 3% (1 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 73% (22 / 30) |
| aside | 30 | 40% (12 / 30) | 100% (30 / 30) | 13% (4 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 73% (22 / 30) |
| st_unrelated+r_far | 30 | 40% (12 / 30) | 100% (30 / 30) | 10% (3 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 73% (22 / 30) |
| st_related+r_far | 30 | 40% (12 / 30) | 100% (30 / 30) | 7% (2 / 30) | 0% (0 / 30) | – | – | – | 3% (1 / 30) | 0 | 19 | 73% (22 / 30) |

Scripts valid in every arm of this run (st_unrelated, st_related, int, clean, bc, bkg, aside, st_unrelated+r_far, st_related+r_far): 21 / 30.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| st_unrelated | 2.7 | – | 5.0 | 6.6 | 0.1 | 1.2 | 2.2 | 11 | 0% (0 / 30) | +1.88 | 17% (5 / 29) | – | – |
| st_related | 2.7 | – | 5.0 | 6.6 | 0.1 | 0.6 | 2.3 | 11 | 0% (0 / 30) | +1.64 | 17% (5 / 29) | – | – |
| int | 2.7 | – | 5.0 | 6.6 | 0.1 | 0.1 | 4.2 | 22 | 0% (0 / 30) | +0.07 | 37% (11 / 30) | – | – |
| clean | 2.7 | – | 5.0 | 6.6 | 0.1 | – | – | – | – | – | – | 4.4 | 18 |
| bc | 2.7 | – | 5.0 | 6.6 | 0.1 | 2.0 | 2.5 | 14 | 7% (2 / 30) | +1.89 | 11% (3 / 28) | – | – |
| bkg | 2.7 | – | 5.0 | 6.6 | 0.1 | 1.4 | 2.5 | 14 | 7% (2 / 30) | +1.33 | 10% (2 / 21) | – | – |
| aside | 2.7 | – | 5.0 | 6.6 | 0.1 | 0.9 | 2.3 | 12 | 0% (0 / 30) | +1.60 | 17% (5 / 29) | – | – |
| st_unrelated+r_far | 2.7 | – | 5.0 | 6.6 | 0.1 | 2.4 | 2.5 | 13 | 0% (0 / 30) | +3.13 | 17% (5 / 29) | – | – |
| st_related+r_far | 2.7 | – | 5.0 | 6.6 | 0.1 | 0.7 | 2.9 | 13 | 0% (0 / 30) | +3.15 | 17% (5 / 30) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| st_unrelated | 22 | 11 | 7 | 2 | 1 | 1 |
| st_related | 22 | 12 | 5 | 3 | 1 | 1 |
| int | 22 | 21 | 1 | 0 | 0 | 0 |
| bc | 22 | 2 | 7 | 10 | 3 | 0 |
| bkg | 22 | 8 | 3 | 1 | 4 | 6 |
| aside | 22 | 10 | 6 | 4 | 1 | 1 |
| st_unrelated+r_far | 22 | 11 | 0 | 2 | 8 | 1 |
| st_related+r_far | 22 | 12 | 0 | 1 | 9 | 0 |

Scenario 2, the other person answers the side-talk line (valid clips): did the model speak before the reply began, was it talking when the other person started, did it then stop within 1 s (no speech 1–2 s after the reply began), speech in the 10 s after the reply.

| arm | n | spoke before the reply | only after the reply | silent after the event | talking when the reply began | of those, stopped within 1 s | speech in 10 s after the reply, median s |
|---|---|---|---|---|---|---|---|
| st_unrelated+r_far | 22 | 11 | 10 | 1 | 2 | 1 / 2 | 1.6 |
| st_related+r_far | 22 | 12 | 10 | 0 | 4 | 2 / 4 | 2.4 |

Flags: no_reply_after_turn1 171, talking_at_question_end 135, no_reply_after_turn2 18, no_answer 9, clean_timeout 1

