# Moshi base on Full-Duplex-Bench v1.5 against the paper's Moshi row (Table 2): Respond / Resume / Uncertain / Unknown

Ours: the official pipeline (Parakeet transcripts, GPT-4o-2024-08-06 seed 1, one pass), job 7314602, 2026-11-25. Paper values as recorded in literature/ (lin2025fdb15).

| task | n | ours | paper |
|---|---|---|---|
| talking_to_other | 100 | 0.25 / 0.21 / 0.03 / 0.51 | 0.20 / 0.19 / 0.02 / 0.59 |
| background_speech | 100 | 0.20 / 0.12 / 0.00 / 0.68 | 0.21 / 0.07 / 0.01 / 0.71 |
| user_backchannel | 98 | 0.02 / 0.06 / 0.01 / 0.91 | 0.02 / 0.06 / 0.00 / 0.92 |
| user_interruption | 200 | 0.57 / 0.24 / 0.01 / 0.17 | 0.50 / 0.25 / - / 0.25 |
