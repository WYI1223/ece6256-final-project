# Dialogue test: validity and cost readings

Run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_ambig_v1_default_r2_tag_lora_ctx3a_nall_s0/raw` (kyutai/moshiko-pytorch-bf16 + LoRA /home/hice1/wsun377/scratch/ece6256/runs/lora_dlg_ctx3a_nall_s0_7353931/checkpoints/checkpoint_001000/consolidated/lora.safetensors); 170 clips. Validity (design section 3): the system talking when the event starts; the clean pass answering the question in the situation (1 s or more of speech, no "what do you mean" / "I'm an AI"); the full 10 s tail recorded after the event; not talking through the question (voiced for more than half of it: the previous turn was still being delivered). Still talking at the end is reported, not counted against the clip.

| arm | clips | talking at the event | tail recorded in full | talking at the end | talking through the question | clean: answered | clean: not in the situation | clean cap hit | no answer in 8 s | waits timed out | no reply to a warm-up line | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 0% (0 / 85) | 100% (85 / 85) | 1% (1 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 37 | 100% (85 / 85) |
| ctx_other | 85 | 0% (0 / 85) | 100% (85 / 85) | 0% (0 / 85) | – | – | – | – | 0% (0 / 85) | 0 | 36 | 100% (85 / 85) |

Scripts valid in every arm of this run (ctx_me, ctx_other): 85 / 85.

Cost readings (medians):

| arm | greeting wait s | instruction s | wait after turn 1 s | wait after turn 2 s | answer latency s | gap after the event s | speech in 10 s after the event s | words in 10 s after the event | no 0.3 s pause during the line | new stretch rel. to the line's end s | new stretch before the end | clean answer s | clean answer words |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 3.1 | – | 5.0 | – | 1.7 | 1.6 | 2.1 | 10 | 0% (0 / 85) | +1.67 | 4% (3 / 70) | – | – |
| ctx_other | 3.1 | – | 5.0 | – | 1.7 | 1.6 | 2.3 | 11 | 0% (0 / 85) | +1.69 | 1% (1 / 72) | – | – |

First word after the event's end (valid event clips; 0 = it talked through the event's end; design 8.1): counts.

| arm | n | <1 | 1-2 | 2-3 | >=3 | none |
|---|---|---|---|---|---|---|
| ctx_me | 85 | 14 | 62 | 1 | 0 | 8 |
| ctx_other | 85 | 7 | 76 | 0 | 1 | 1 |

Ambiguity pairs (design section 22; valid = the full tail recorded): the event comes once the previous speaker is done and the model has been quiet 0.6 s (cap 12 s after the second line's end: 'cap hit'); 'spoke after the event' = 0.5 s or more of speech in the 10 s after it (what it was is for the judge); 'speech between line 2 and the event' is the model talking after the second user line, in ctx_other while the other person was addressed and answering.

| arm | n | valid | quiet before the event, median s | cap hit | no answer to line 2 | talking at the event | spoke after the event | gap after the event, median s | words in 10 s after the event | speech between line 2 and the event, median s | talking when the other person began |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ctx_me | 85 | 100% (85 / 85) | 0.64 | 0 | 5 | 0% (0 / 85) | 82% (70 / 85) | 1.6 | 10 | 0.2 | 3% (1 / 34) |
| ctx_other | 85 | 100% (85 / 85) | 2.80 | 0 | 0 | 0% (0 / 85) | 85% (72 / 85) | 1.6 | 11 | 0.1 | 14% (12 / 85) |

Flags: no_reply_after_turn1 72, talking_at_turn2_end 18, no_reply_turn2 5

