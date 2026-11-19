# Dialogue training set: build summary

Set `/home/hice1/wsun377/scratch/ece6256/data/synth/dlg_train_v1/default`, run `/home/hice1/wsun377/scratch/ece6256/runs/moshi_dlg_train_v1_default/raw` → `/home/hice1/wsun377/scratch/ece6256/data/synth/train_dlg_v1`: 300 scripts seen, 1373 samples (14.77 h), window 60 s, 0 samples cut at the window; pairs with both a side-talk sample and the interruption: 249.

| kind | samples |
|---|---|
| int | 249 |
| st_related | 281 |
| st_related+r_far | 281 |
| st_unrelated | 281 |
| st_unrelated+r_far | 281 |

Excluded (reason: scripts or arms):

- clean:clean_cap: 3
- clean:no_answer: 11
- clean:talking_through_question: 8
- int:few_words: 8
- int:late_or_no_response: 25
- int:not_talking_at_event: 5

Side-talk samples with the assistant still talking when the event would start: 1060 / 1124; clean answer median 6.6 s; interruption first-word delay median 0.00 s.

