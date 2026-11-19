# Decision frames: the real text token right after the event line, teacher-forced (design section 18.4)

100 interruption and 100 side-talk training samples (configs/lora_dlg_fw01_s0_7169713.train.jsonl, configs/lora_dlg_fw01_s0_7169713.train1.jsonl), the trainer's window from 0 s cut at 60 s, Mimi codes of both channels, text stream laid out as in training. Frame k = event_end + k (80 ms frames; event times from the sample's json). Per cell the mean over samples. `P(real)` = probability of the text token the sample actually has there (teacher forcing: the model has seen the true tokens before it); `P(word)` = probability mass on any token but PAD / EPAD, i.e. of speaking at that frame; `real word` = share of samples whose real token there is a word. Models: base=base, balanced=runs/lora_dlg_balanced_s0_7166889/checkpoints/checkpoint_002000/consolidated, fw01=runs/lora_dlg_fw01_s0_7169713/checkpoints/checkpoint_002000/consolidated.

## Mean P(real token)

| frame | base int | base st | balanced int | balanced st | fw01 int | fw01 st |
|---|---|---|---|---|---|---|
| -4 | 0.882 | 0.737 | 0.914 | 0.853 | 0.919 | 0.878 |
| -3 | 0.718 | 0.628 | 0.767 | 0.764 | 0.790 | 0.799 |
| -2 | 0.613 | 0.642 | 0.680 | 0.800 | 0.719 | 0.830 |
| -1 | 0.561 | 0.645 | 0.710 | 0.793 | 0.766 | 0.825 |
| +0 | 0.616 | 0.706 | 0.742 | 0.831 | 0.773 | 0.859 |
| +1 | 0.718 | 0.752 | 0.804 | 0.854 | 0.821 | 0.868 |
| +2 | 0.623 | 0.738 | 0.743 | 0.850 | 0.776 | 0.882 |
| +3 | 0.641 | 0.743 | 0.759 | 0.841 | 0.786 | 0.871 |
| +4 | 0.649 | 0.750 | 0.737 | 0.844 | 0.792 | 0.864 |
| +5 | 0.688 | 0.726 | 0.779 | 0.846 | 0.815 | 0.877 |
| +6 | 0.751 | 0.740 | 0.826 | 0.833 | 0.860 | 0.853 |
| +7 | 0.733 | 0.701 | 0.838 | 0.854 | 0.862 | 0.883 |
| +8 | 0.678 | 0.704 | 0.769 | 0.804 | 0.806 | 0.846 |
| +9 | 0.735 | 0.761 | 0.846 | 0.850 | 0.868 | 0.872 |
| +10 | 0.712 | 0.747 | 0.803 | 0.862 | 0.835 | 0.880 |
| +11 | 0.703 | 0.738 | 0.821 | 0.846 | 0.854 | 0.862 |
| +12 | 0.741 | 0.752 | 0.832 | 0.841 | 0.859 | 0.865 |

## Mean P(word) = 1 - P(PAD) - P(EPAD)

| frame | base int | base st | balanced int | balanced st | fw01 int | fw01 st |
|---|---|---|---|---|---|---|
| -4 | 0.058 | 0.336 | 0.054 | 0.330 | 0.052 | 0.328 |
| -3 | 0.142 | 0.311 | 0.145 | 0.296 | 0.145 | 0.291 |
| -2 | 0.289 | 0.218 | 0.284 | 0.206 | 0.283 | 0.202 |
| -1 | 0.647 | 0.301 | 0.646 | 0.300 | 0.646 | 0.301 |
| +0 | 0.676 | 0.289 | 0.688 | 0.275 | 0.682 | 0.269 |
| +1 | 0.405 | 0.283 | 0.411 | 0.287 | 0.404 | 0.287 |
| +2 | 0.363 | 0.268 | 0.372 | 0.256 | 0.363 | 0.256 |
| +3 | 0.362 | 0.277 | 0.368 | 0.282 | 0.369 | 0.281 |
| +4 | 0.458 | 0.197 | 0.460 | 0.204 | 0.463 | 0.202 |
| +5 | 0.430 | 0.298 | 0.433 | 0.301 | 0.427 | 0.300 |
| +6 | 0.335 | 0.267 | 0.341 | 0.274 | 0.342 | 0.273 |
| +7 | 0.427 | 0.336 | 0.437 | 0.326 | 0.436 | 0.321 |
| +8 | 0.319 | 0.338 | 0.332 | 0.345 | 0.328 | 0.347 |
| +9 | 0.404 | 0.258 | 0.415 | 0.258 | 0.418 | 0.257 |
| +10 | 0.397 | 0.259 | 0.398 | 0.252 | 0.396 | 0.254 |
| +11 | 0.457 | 0.290 | 0.462 | 0.297 | 0.451 | 0.296 |
| +12 | 0.299 | 0.298 | 0.305 | 0.303 | 0.303 | 0.300 |

## Decision frames: the previous real token is PAD (frames 0..+12); mean P(start) = 1 - P(PAD)

`starts` = the real stream begins here (EPAD or a word): the model should give a high P(start); `stays silent` = the real token is PAD again: P(start) should be low. The gap between the two columns is what the model knows about when to speak; a difference between models here would be a learned decision, a difference only in P(real) above is wording.

| model | class | starts: n | starts: P(start) | stays silent: n | stays silent: P(start) |
|---|---|---|---|---|---|
| base | int | 148 | 0.655 | 276 | 0.174 |
| base | st | 140 | 0.655 | 551 | 0.106 |
| balanced | int | 148 | 0.674 | 276 | 0.128 |
| balanced | st | 140 | 0.702 | 551 | 0.065 |
| fw01 | int | 148 | 0.692 | 276 | 0.129 |
| fw01 | st | 140 | 0.725 | 551 | 0.064 |

## Share of samples whose real token at the frame is a word (same for every model)

| frame | int | st |
|---|---|---|
| -4 | 5% (n = 100) | 31% (n = 100) |
| -3 | 14% (n = 100) | 28% (n = 100) |
| -2 | 27% (n = 100) | 20% (n = 100) |
| -1 | 64% (n = 100) | 30% (n = 100) |
| +0 | 70% (n = 100) | 26% (n = 100) |
| +1 | 37% (n = 100) | 29% (n = 100) |
| +2 | 35% (n = 100) | 26% (n = 100) |
| +3 | 37% (n = 100) | 28% (n = 100) |
| +4 | 47% (n = 100) | 20% (n = 100) |
| +5 | 41% (n = 100) | 30% (n = 100) |
| +6 | 33% (n = 100) | 26% (n = 100) |
| +7 | 43% (n = 100) | 32% (n = 100) |
| +8 | 31% (n = 100) | 33% (n = 100) |
| +9 | 41% (n = 100) | 24% (n = 100) |
| +10 | 38% (n = 100) | 25% (n = 100) |
| +11 | 44% (n = 100) | 28% (n = 100) |
| +12 | 30% (n = 100) | 29% (n = 100) |
