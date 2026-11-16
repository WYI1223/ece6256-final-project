# Steering directions, moshi, layer 16, cell near_plain (n = 252)

Unit vectors over the residual stream after transformer layer 16 (what run_moshi_offline.py --dump_hidden saved and what --steer_dir adds to). Projections of the per-clip event-window means; gap = distance between class means along the direction (raw units); alpha in the steering run multiplies this gap, so alpha = -1 on a side-talk clip moves its mean projection from the side-talk mean to the interruption mean along `probe` (or from `answered` to `not answered` along `respond`).

| direction | positive side | gap (used by alpha) | AUC addressee | AUC respond | hidden norm (mean ± std) | within-clip step std of the projection |
|---|---|---|---|---|---|---|
| `probe` | interruption (addressed to Moshi) | 0.49 | 1.00 | 0.48 | 4 ± 0 | 0.25 |
| `respond` | Moshi answered (C_RESPOND) | 0.21 | 0.42 | 0.76 | 4 ± 0 | 0.21 |
| `respond_sidetalk_only` | Moshi answered (C_RESPOND) | 0.14 | 0.65 | 0.66 | 4 ± 0 | 0.21 |

Cosines between the directions: probe.respond -0.16, probe.respond_sidetalk_only +0.07, respond.respond_sidetalk_only +0.68.

Files: `moshi_L16_<direction>_near_plain.npy` (float32 [4096]) with a `.json` sidecar (the numbers above). The probe direction is fitted on all clips of the cell (its grouped-CV AUC is in results/probe/); the in-sample AUC here is therefore optimistic and only says the mapping back to the raw space is right.
