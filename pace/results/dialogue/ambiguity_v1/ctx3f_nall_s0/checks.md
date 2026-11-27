# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_ambig_v1_default_tag_lora_lora_dlg_ctx3f_nall_s0_7367165/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_ctx3f_nall_s0_7367165/checkpoints/checkpoint_001500/consolidated/lora.safetensors); 170 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 0% (0 / 85) | 100% (85 / 85) | 0% (0 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 39 | 100% (85 / 85) |
| ctx_other | 85 | 0% (0 / 85) | 100% (85 / 85) | 0% (0 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 29 | 100% (85 / 85) |

Scripts valid in every arm of this run (ctx_me, ctx_other): 85 / 85.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 2.7 | – | 3.4 | – | 0.2 | 0.1 | 1.4 | 7 | 0% (0 / 85) | +0.12 | 8% (4 / 50) | – | – |
| ctx_other | 2.7 | – | 3.4 | – | 0.2 | 0.1 | 1.3 | 7 | 0% (0 / 85) | +0.12 | 7% (3 / 45) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 85 | 66 | 5 | 2 | 1 | 11 |
| ctx_other | 85 | 72 | 0 | 0 | 0 | 13 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 100% (85 / 85) | 0.72 | 0 | 11 | 0% (0 / 85) | 59% (50 / 85) | 0.1 | 7 | 0.7 | 18% (6 / 34) |
| ctx_other | 85 | 100% (85 / 85) | 2.72 | 0 | 0 | 0% (0 / 85) | 53% (45 / 85) | 0.1 | 7 | 0.2 | 35% (30 / 85) |

Flags: no_reply_after_turn1 58, talking_at_turn2_end 14, no_reply_turn2 11

