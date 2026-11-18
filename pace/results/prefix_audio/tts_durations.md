# Rendered length of the prefix lines (A3)

Manifest `data/synth/tts_test_v0/manifest.jsonl`; conditions of `synth/configs/prefix_conds.json`; gap before the question 3.0 s; paired differences against I1 (`lead_i1_v2`) over the events both keys have, 2000 event bootstraps (seed 0). "Played" adds the tone bursts of a condition with beeps to the rendered speech. Lines of a `ref` voice are one shared render.

| condition | key | voice | words | lines | median s | mean s | range s | words / s | played + gap s | vs I1 paired: median; mean [95% CI]; I1 longer in |
|---|---|---|---|---|---|---|---|---|---|---|
| (earlier wording) | `lead_i1` | same | 30 | 10 | 9.9 | 9.99 | 8.2–12.4 | 3.02 | 12.9 | +0.60; +0.58 [+0.23, +0.90]; 9 / 10 |
| (earlier wording) | `lead_i0` | same | 23 | 10 | 6.8 | 6.73 | 5.9–7.6 | 3.40 | 9.8 | +3.98; +3.84 [+3.44, +4.26]; 10 / 10 |
| I1 | `lead_i1_v2` | same | 33 | 126 | 10.2 | 10.31 | 8.7–12.5 | 3.22 | 13.2 | reference |
| (earlier wording) | `lead_i0_v2` | same | 32 | 126 | 8.5 | 8.49 | 6.6–10.4 | 3.77 | 11.5 | +1.80; +1.82 [+1.70, +1.94]; 125 / 126 |
| I2 | `lead_i2` | ref | 35 | 1 | 11.6 | 11.60 | 11.6–11.6 | 3.02 | 17.1 (2.5 of beeps) | -1.36 (medians; no shared events) |
| I0 | `lead_i0_v3` | same | 36 | 126 | 9.7 | 9.85 | 7.8–13.6 | 3.70 | 12.7 | +0.46; +0.46 [+0.33, +0.60]; 97 / 126 |

words / s = words of the line / median rendered length. A positive paired difference means the I1 line is longer.

