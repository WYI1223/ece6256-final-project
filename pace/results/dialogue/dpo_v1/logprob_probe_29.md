# Log-probability probe, design sections 28.2 and 29

The 600 (preferred, rejected) pairs of 28.2, 150 per variant (seed 42, configs/dpo_probe_*.jsonl); lp = sum over the text-stream frames [tag, tag + 25) of the log-probability of the target token (no-answer pairs: from the frame where the two text streams first differ); the same pairs for every adapter. Rows of 28.2 as in logprob_probe_28.md; added: design 29 (a) dpo2_nall_s1 (jobs 7287059 / probe 7287062) and (b) sft3_nall_s0 (7286950 / 7286953). The s1 start itself was probed only on the no-answer pairs (reference pass 7286949: mean −8.2, median −7.9, share > 0 0.046, ref_noans_s1_summary.md).

| variant | adapter | mean lp(pos) − lp(neg) | median | share > 0 | mean lp(pos) | mean lp(neg) |
|---|---|---|---|---|---|---|
| no answer: silent | start (nall s0) | -8.2 | -7.6 | 0.05 | -10.9 | -2.8 |
| no answer: silent | +1000 SFT + DPO steps (dpo, 27.5) | -5.6 | -6.3 | 0.17 | -9.8 | -4.2 |
| no answer: silent | +1000 SFT + DPO steps with no-answer pairs (dpo2) | +78.7 | +79.9 | 1.00 | -8.9 | -87.6 |
| no answer: silent | +1000 SFT + DPO steps with no-answer pairs, from the s1 start (dpo2_nall_s1, 29 (a)) | +84.4 | +86.5 | 1.00 | -8.9 | -93.2 |
| no answer: silent | +1000 SFT steps on the same three sources, no preference term (sft3_nall_s0, 29 (b)) | -5.0 | -5.3 | 0.13 | -8.1 | -3.1 |
| side-talk: tag me + response | start (nall s0) | +25.8 | +26.5 | 0.99 | -10.0 | -35.9 |
| side-talk: tag me + response | +1000 SFT steps (sft2, 27.5) | +31.1 | +31.6 | 1.00 | -7.8 | -38.8 |
| side-talk: tag me + response | +1000 SFT + DPO steps (dpo, 27.5) | +97.2 | +95.3 | 1.00 | -9.0 | -106.2 |
| side-talk: tag me + response | +1000 SFT + DPO steps with no-answer pairs (dpo2) | +90.9 | +89.9 | 1.00 | -9.4 | -100.2 |
| side-talk: tag me + response | +1000 SFT + DPO steps with no-answer pairs, from the s1 start (dpo2_nall_s1, 29 (a)) | +95.1 | +95.6 | 1.00 | -9.5 | -104.6 |
| side-talk: tag me + response | +1000 SFT steps on the same three sources, no preference term (sft3_nall_s0, 29 (b)) | +30.5 | +30.6 | 1.00 | -7.7 | -38.1 |
| int (a): tag other + continue | start (nall s0) | +5.2 | +5.5 | 0.77 | -12.6 | -17.8 |
| int (a): tag other + continue | +1000 SFT steps (sft2, 27.5) | +7.9 | +8.1 | 0.88 | -9.8 | -17.7 |
| int (a): tag other + continue | +1000 SFT + DPO steps (dpo, 27.5) | +65.8 | +68.0 | 1.00 | -11.4 | -77.1 |
| int (a): tag other + continue | +1000 SFT + DPO steps with no-answer pairs (dpo2) | +61.8 | +64.0 | 1.00 | -12.3 | -74.1 |
| int (a): tag other + continue | +1000 SFT + DPO steps with no-answer pairs, from the s1 start (dpo2_nall_s1, 29 (a)) | +61.5 | +63.0 | 1.00 | -12.5 | -74.0 |
| int (a): tag other + continue | +1000 SFT steps on the same three sources, no preference term (sft3_nall_s0, 29 (b)) | +6.7 | +6.8 | 0.87 | -10.7 | -17.4 |
| int (b): tag me + continue | start (nall s0) | +1.6 | +1.7 | 0.61 | -12.6 | -14.2 |
| int (b): tag me + continue | +1000 SFT steps (sft2, 27.5) | +3.9 | +3.9 | 0.75 | -9.8 | -13.7 |
| int (b): tag me + continue | +1000 SFT + DPO steps (dpo, 27.5) | +49.4 | +53.4 | 1.00 | -11.4 | -60.8 |
| int (b): tag me + continue | +1000 SFT + DPO steps with no-answer pairs (dpo2) | +43.8 | +46.6 | 0.98 | -12.3 | -56.1 |
| int (b): tag me + continue | +1000 SFT + DPO steps with no-answer pairs, from the s1 start (dpo2_nall_s1, 29 (a)) | +45.5 | +48.7 | 0.98 | -12.5 | -58.0 |
| int (b): tag me + continue | +1000 SFT steps on the same three sources, no preference term (sft3_nall_s0, 29 (b)) | +2.6 | +2.7 | 0.70 | -10.7 | -13.2 |
