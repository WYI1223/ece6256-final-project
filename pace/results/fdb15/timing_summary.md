# Full-Duplex-Bench v1.5, official timing step (get_timing.py, silero VAD): stop latency = user / model overlap length, response latency = gap from the user's end to the model's onset

| system | task | clips | stop latency n / mean s / median s | response latency n / mean s / median s |
|---|---|---|---|---|
| base | talking_to_other | 100 | 176 / 1.06 / 1.21 | 101 / 3.58 / 4.45 |
| base | background_speech | 100 | 135 / 1.03 / 1.21 | 58 / 3.00 / 2.72 |
| base | user_backchannel | 98 | 112 / 1.25 / 1.37 | 15 / 2.39 / 1.64 |
| base | user_interruption | 200 | 366 / 1.34 / 1.47 | 250 / 1.32 / 0.61 |
| nall_s0 | talking_to_other | 100 | 110 / 0.98 / 0.99 | 31 / 3.50 / 4.48 |
| nall_s0 | background_speech | 100 | 91 / 0.95 / 0.96 | 6 / 2.47 / 2.56 |
| nall_s0 | user_backchannel | 98 | 91 / 1.08 / 1.21 | 1 / 0.20 / 0.20 |
| nall_s0 | user_interruption | 200 | 219 / 1.11 / 1.21 | 106 / 1.63 / 0.21 |
| dpo2_nall_s0 | talking_to_other | 100 | 124 / 0.99 / 1.10 | 70 / 3.70 / 4.55 |
| dpo2_nall_s0 | background_speech | 100 | 100 / 0.94 / 0.91 | 27 / 3.46 / 4.58 |
| dpo2_nall_s0 | user_backchannel | 98 | 89 / 1.13 / 1.28 | 10 / 2.97 / 3.46 |
| dpo2_nall_s0 | user_interruption | 200 | 296 / 1.05 / 1.16 | 249 / 1.68 / 1.38 |
| dpo2_nall_s1 | talking_to_other | 100 | 121 / 0.97 / 1.08 | 65 / 3.63 / 4.55 |
| dpo2_nall_s1 | background_speech | 100 | 96 / 0.99 / 1.00 | 26 / 3.43 / 4.58 |
| dpo2_nall_s1 | user_backchannel | 98 | 82 / 1.17 / 1.28 | 5 / 3.23 / 4.58 |
| dpo2_nall_s1 | user_interruption | 200 | 299 / 1.04 / 1.15 | 239 / 1.67 / 1.41 |
| roll_nall_s0 | talking_to_other | 100 | 118 / 0.93 / 0.94 | 58 / 3.39 / 4.39 |
| roll_nall_s0 | background_speech | 100 | 96 / 1.01 / 0.96 | 21 / 3.10 / 4.39 |
| roll_nall_s0 | user_backchannel | 98 | 91 / 1.11 / 1.21 | 8 / 2.25 / 1.46 |
| roll_nall_s0 | user_interruption | 200 | 263 / 1.10 / 1.18 | 202 / 1.75 / 0.32 |
| cap2_nall_s0 | talking_to_other | 100 | 125 / 0.87 / 0.80 | 86 / 2.19 / 1.64 |
| cap2_nall_s0 | background_speech | 100 | 110 / 0.84 / 0.80 | 61 / 2.06 / 1.76 |
| cap2_nall_s0 | user_backchannel | 98 | 91 / 1.05 / 1.21 | 26 / 2.19 / 2.00 |
| cap2_nall_s0 | user_interruption | 200 | 307 / 0.90 / 0.83 | 307 / 1.43 / 1.19 |
| cap2_nall_s1 | talking_to_other | 100 | 113 / 0.88 / 0.86 | 123 / 1.72 / 1.48 |
| cap2_nall_s1 | background_speech | 100 | 115 / 0.89 / 0.86 | 90 / 1.87 / 1.88 |
| cap2_nall_s1 | user_backchannel | 98 | 101 / 0.96 / 0.99 | 59 / 2.21 / 2.02 |
| cap2_nall_s1 | user_interruption | 200 | 323 / 0.93 / 0.92 | 365 / 1.39 / 1.35 |
| mc_full_nall_s0 | talking_to_other | 100 | 108 / 1.02 / 1.15 | 39 / 3.18 / 2.56 |
| mc_full_nall_s0 | background_speech | 100 | 88 / 1.02 / 1.12 | 15 / 2.08 / 1.92 |
| mc_full_nall_s0 | user_backchannel | 98 | 84 / 1.11 / 1.29 | 12 / 2.20 / 1.25 |
| mc_full_nall_s0 | user_interruption | 200 | 293 / 1.09 / 1.15 | 203 / 1.78 / 1.57 |
