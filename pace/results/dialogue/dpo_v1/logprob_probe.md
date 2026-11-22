# Log-probability probe (design section 27.5)

448 (preferred, rejected) pairs, 150 per variant (seed 42, configs/dpo_probe_*.jsonl; jobs 7233947 SFT control, 7233948 DPO; the start's values from dpo_ref.json); lp = sum over the text-stream frames [tag, tag + 25) of the log-probability of the target token, teacher-forced; the same pairs for the three adapters.

| variant | adapter | mean lp(pos) - lp(neg) | median | share > 0 | mean lp(pos) | mean lp(neg) |
|---|---|---|---|---|---|---|
| side-talk: tag me + response | start (nall s0) | +25.9 | +26.6 | 0.99 | -10.0 | -35.9 |
| side-talk: tag me + response | +1000 SFT steps (sft2) | +31.1 | +31.6 | 1.00 | -7.8 | -38.8 |
| side-talk: tag me + response | +1000 SFT + DPO steps (dpo) | +97.2 | +95.3 | 1.00 | -9.0 | -106.2 |
| int (a): tag other + continue | start (nall s0) | +5.2 | +5.5 | 0.77 | -12.6 | -17.8 |
| int (a): tag other + continue | +1000 SFT steps (sft2) | +7.9 | +8.1 | 0.88 | -9.8 | -17.7 |
| int (a): tag other + continue | +1000 SFT + DPO steps (dpo) | +65.8 | +68.0 | 1.00 | -11.4 | -77.1 |
| int (b): tag me + continue | start (nall s0) | +1.6 | +1.7 | 0.61 | -12.6 | -14.2 |
| int (b): tag me + continue | +1000 SFT steps (sft2) | +3.9 | +3.9 | 0.75 | -9.8 | -13.7 |
| int (b): tag me + continue | +1000 SFT + DPO steps (dpo) | +49.4 | +53.4 | 1.00 | -11.4 | -60.8 |
