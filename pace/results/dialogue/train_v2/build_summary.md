# Dialogue training set: build summary

Set `/home/hice1/wsun377/scratch/ece6256/data/synth/dlg_train_v2/default`, run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_train_v2_default/raw` → `/home/hice1/wsun377/scratch/ece6256/data/synth/train_dlg_v2`: 508 scripts seen, 2333 samples (25.28 h), window 60 s, 1 samples cut at the window; pairs with both a side-talk sample and the interruption: 437.

| kind | samples |
|---|---|
| int | 437 |
| st_related | 474 |
| st_related+r_far | 474 |
| st_unrelated | 474 |
| st_unrelated+r_far | 474 |

Excluded (reason: scripts or arms):

- clean:clean_cap: 10
- clean:no_answer: 18
- clean:talking_through_question: 13
- int:few_words: 5
- int:late_or_no_response: 26
- int:not_talking_at_event: 11

Side-talk samples with the assistant still talking when the event would start: 1748 / 1896; clean answer median 6.6 s; interruption first-word delay median 0.00 s.

