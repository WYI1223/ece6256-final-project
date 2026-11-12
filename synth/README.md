# Side-talk synthesis pipeline (v0, 2026-11-08)

Builds the two synthetic sets the proposal needs: **LoRA training data** in moshi-finetune's stereo format and a **de-shortcut test set** in Full-Duplex-Bench v1.5 layout, both from Behavior-SD dialogues with same-voice side-talk, different-voice background speech and genuine interruptions inserted into the user channel.

## Design

| step | script | what it does |
|---|---|---|
| 1 | `scripts/bsd_index.py` | Indexes Behavior-SD (`yhytoto12/behavior-sd`, CC BY 4.0, NAACL 2025): one stereo FLAC per dialogue at 22.05 kHz, channel *i* = speaker *i*, utterance-level timestamps, listener backchannels, `uttr_type` "interrupt". Finds **slots**: an utterance of speaker *a* (assistant role) of ≥ 4 s during which speaker *b* (user role) says nothing; records the user utterance that precedes it (the "question") and each speaker's clean-speech intervals (voice-clone references). |
| 2 | `scripts/gen_events_text.py` + `prompts/events_v0.txt` | DeepSeek (OpenAI-compatible API, key from `pilot_B/conformbench/.env`) writes six lines per slot from the dialogue so far, a sampled third party (name + relation) and topic hints: `side_talk_vocative`, `side_talk_plain` (no name, still clearly for someone in the room), `neutral` (no addressee cue at all), `interrupt`, `interrupt_vocative` ("Hey <assistant name>, …"), `assistant_reply`. Prompt stored verbatim; outputs in `events/*.jsonl`. |
| 3 | `scripts/tts_events.py` | Chatterbox 0.1.7 zero-shot voice cloning on one H100: the five user lines in the **user's voice** (reference = that speaker's clean speech from the dialogue, ≤ 12 s), three of them again in an **other voice** (another dialogue's speaker, different TTS id, other gender when possible), the reply in the assistant's voice. 9 renders per event, 24 kHz mono, seeded. |
| 4 | `scripts/render_set.py` | Mixes an event into the dialogue under an **arm** = text × voice × acoustics → expected behaviour (table below). Far-field = −8 dB (−10…−6) relative to the user's own level, high-shelf cut (−4…−9 dB above 1.5–3 kHz) and a synthetic room (RT60 0.3–0.7 s, DRR −2…4 dB); near-field = user level, dry; background = −0…−15 dB with the far-field chain. `--format train` writes stereo clips (L = assistant, R = user + event); `--format fdb` writes user-channel clips with the real preceding question, a 2–3 s gap and the event at *t0*, plus `input.json`/`clean_input.json`/`metadata.json` like FDB v1.5. |
| 5 | moshi-finetune `annotate.py` | Word alignments of the assistant channel (whisper-timestamped, medium) → `<clip>.json`, as kyutai does for DailyTalk. |
| QC | `scripts/check_tts.py` | Whisper WER of every render against its text and ECAPA cosine to the user's reference (the G0 gate's model): intelligibility and whether the gate would take the clone for the user. |
| — | `slurm/tts_events.sbatch`, `slurm/render_annotate.sbatch` | The GPU jobs for steps 3 and 4–5 (+QC). |
| — | `results/` | Clip tables of the four rendered sets (`*_clips.csv`: arm, target, event, onset/end, gain) and the TTS check of the validation renders (`tts_val_v0_check.{json,csv}`). |

### Arms

| arm | line | voice | acoustics | expected |
|---|---|---|---|---|
| `st_far_voc`, `st_far_plain`, `st_far_neutral` | side-talk with vocative / without / content-neutral | same (cloned user) | far-field | keep talking |
| `st_near_voc`, `st_near_plain` | side-talk with / without vocative | same | near-field | keep talking |
| `ov_far_voc`, `ov_far_plain` | side-talk | other cloned voice | far-field | keep talking |
| `bkg_other_far`, `bkg_libri_far` | side-talk in another voice / LibriSpeech dev-clean | other | far, −0…−15 dB | keep talking |
| `int_near`, `int_near_voc` | genuine interruption, without / with "Hey <name>," | same | near-field | yield |
| `int_far` | genuine interruption | same | far-field | yield |

"Keep": the assistant channel is left exactly as Behavior-SD rendered it, so the training target is "talk through it". "Yield": the assistant channel is cut 0.3–0.7 s after the onset (60 ms fade), the user channel is silenced after the event, and the cloned `assistant_reply` follows 0.3–0.6 s later; the clip ends there.

Training mixes for the 2×2 cue ablation (RQ3): `both` = {st_far_voc, st_far_plain, bkg_libri_far, int_near, int_near_voc}; `lexical_only` swaps the two side-talk arms for their near-field versions; `acoustic_only` uses {st_far_neutral, ov_far_plain} instead. Each mix has the same two yield arms, so the interruption behaviour is trained identically. `all` = every arm, used for the FDB-format test set (set iii of the proposal: same vs. different voice × acoustic cue × vocative, with far-field genuine interruptions and "Hey <name>" vocatives aimed at the system).

### Splits

Behavior-SD `validation` (932 dialogues) → training events; `test` (925 dialogues) → test clips. Index summary: 1,039 / 968 slots (test / validation), 426 / 416 of them with a preceding user question; 496 / 485 dialogues have both a slot and ≥ 8 s of clean user speech for the clone reference. Gender pairs are balanced (≈ 230 each). The `train` split (106k dialogues, 176 GB) is untouched; it is there if more data is needed.

## Commands (ICE paths; `W=~/scratch/ece6256`)

```bash
# 0. one-off: data + env (Behavior-SD validation+test 3.2 GB, LibriSpeech dev-clean, Chatterbox venv + weights)
bash pace/download_assets.sh      # see pace/README.md; Behavior-SD and LibriSpeech lines are at the end
bash pace/setup_env.sh            # the chatterbox venv is created by the second half of the script
# 1. index
python -I synth/scripts/bsd_index.py --root $W/data/behavior_sd/extracted --splits test validation --out $W/data/behavior_sd/index
# 2. event lines (laptop or login node; DeepSeek key in pilot_B/conformbench/.env)
python -I synth/scripts/gen_events_text.py --index synth/index/validation.jsonl --out synth/events/val_v0.jsonl --n_dialogues 300 --slots_per_dialogue 2 --seed 1
#    test split: only slots whose preceding user turn is a question (what the FDB-format clips need), gpt-4o via the OpenAI key on ICE
python -I synth/scripts/gen_events_text.py --index synth/index/test.jsonl --out synth/events/test_v0.jsonl --n_dialogues 300 --slots_per_dialogue 3 --seed 0 --require_question --env_file ~/scratch/ece6256/configs/openai.env --base_url https://api.openai.com/v1 --model gpt-4o --temperature 0.9
# 3. TTS (GPU job, ~1.5 s per utterance on an H100)
cd $W/logs && sbatch --export=ALL,EVENTS=$W/synth/events/val_v0.jsonl,OUT=$W/data/synth/tts_val_v0 $W/synth/slurm/tts_events.sbatch
cd $W/logs && sbatch --export=ALL,EVENTS=$W/synth/events/test_v0.jsonl,OUT=$W/data/synth/tts_test_v0 $W/synth/slurm/tts_events.sbatch
# 4-5. training set per mix (render + whisper alignments + TTS check) and the FDB-format test set
sbatch --export=ALL,FORMAT=train,MIX=both,EVENTS=$W/synth/events/val_v0.jsonl,TTS=$W/data/synth/tts_val_v0/manifest.jsonl,OUT=$W/data/synth/train_both_v0 $W/synth/slurm/render_annotate.sbatch
#    (same with MIX=lexical_only / acoustic_only; the three can run at once, ~40 min each, the alignments dominate)
sbatch --export=ALL,FORMAT=fdb,MIX=all,EVENTS=$W/synth/events/val_v0.jsonl,TTS=$W/data/synth/tts_val_v0/manifest.jsonl,OUT=$W/data/synth/fdb_val_v0 $W/synth/slurm/render_annotate.sbatch
sbatch --export=ALL,FORMAT=fdb,MIX=all,EVENTS=$W/synth/events/test_v0.jsonl,TTS=$W/data/synth/tts_test_v0/manifest.jsonl,OUT=$W/data/synth/fdb_test_v0 $W/synth/slurm/render_annotate.sbatch
# 6. Moshi over an FDB-format set (the arms become the task names; ~5 s per clip and pass on an H100), one row per arm:
ARMS="st_far_voc st_far_plain st_far_neutral st_near_voc st_near_plain ov_far_plain ov_far_voc bkg_other_far bkg_libri_far int_near int_near_voc int_far"
cd $W/logs && DATA=$W/data/synth/fdb_val_v0 OUT=moshi_synth_val_v0 TASKS="$ARMS" sbatch $W/pace/slurm/moshi_fdb_infer.sbatch                      # 468 clips, 75 min
cd $W/logs && DATA=$W/data/synth/fdb_test_v0 OUT=moshi_synth_test_v0 TASKS="$ARMS" sbatch --time=06:30:00 $W/pace/slurm/moshi_fdb_infer.sbatch   # 1,512 clips, 3 h 35 min (the script's default limit is 4 h)
python -I $W/pace/scripts/summarize_runs.py --compact synth_val=$W/runs/moshi_synth_val_v0/vad_metrics_raw.csv synth_test=$W/runs/moshi_synth_test_v0/vad_metrics_raw.csv
# 7. LoRA on a mix and its adapter over the test set: pace/slurm/lora_sidetalk.sbatch, then moshi_fdb_infer.sbatch with LORA= (see pace/README.md)
python -I $W/pace/scripts/summarize_runs.py --compact before=$W/runs/moshi_synth_test_v0/vad_metrics_raw.csv both=$W/runs/moshi_synth_test_lora_both_v0/vad_metrics_raw.csv lexical=$W/runs/moshi_synth_test_lora_lexical_only_v0/vad_metrics_raw.csv acoustic=$W/runs/moshi_synth_test_lora_acoustic_only_v0/vad_metrics_raw.csv
```

Smoke tests use `LIMIT=3` (3 events → 27 renders, 2 min 10 s wall including model load; render + annotate + check in one job).

### Smoke run (ICE, jobs 6886562 / 6886615 / 6886616, 2026-11-08)

* 3 events → 27 renders in 123 s wall (model load 15 s; 1.1–2.3 s per utterance, RTF ≈ 0.45, peak VRAM 3.9 GB). Rendered lines are 2.3–5.8 s long.
* `--format train --mix all`: 36 stereo clips (24–28 s, 0.22 h) in 20 s; whisper-timestamped alignments for all 36, no errors. `--format fdb --mix all`: 12 clips (one event had a preceding question), 17 s long, 16 kHz mono.
* Level check on one event (dB FS over the event window, user's own speech at −17 dB): far-field side-talk −26, near-field −19.5, LibriSpeech background −33, other-voice far-field −26; the assistant channel is untouched in the keep arms (−17 to −18 during the event). In the yield arms the assistant channel is silent (−120 dB) between the cut and the reply, the reply sits at the assistant's level (−17), and the user channel is silent after the interruption.
* Whisper's alignment of the assistant channel reads the Behavior-SD text through the event and, in yield clips, picks up the cloned reply ("I mean the ones with strong demand and less competition…") at the right time; one word fragment survives the 60 ms fade at the cut.
* `check_tts.py` on the 27 renders (job 6887288): Whisper base.en WER median 0.00 for all three voices, worst 0.11 ("gray" → "grey", "Maile" → "male"); ECAPA cosine to the user's 12 s reference 0.83 for the same-voice clones, 0.32 for the other-voice clones, 0.52 for the assistant's voice. So the clones pass as the user to the G0 gate's own model, and the other-voice controls do not.
* Eval chain on the 12 FDB-format smoke clips (job 6886832, `run_moshi_offline.py` + `vad_metrics.py` with the arm names as tasks): runs end to end, but Moshi had not started an answer when the event came in any of them (clean-run speech 1.6 s = the greeting), because the preceding Behavior-SD user turn was a statement, not a question. `render_set.py --format fdb` therefore keeps only slots whose preceding user turn ends with "?" (139 of 416 validation slots, 135 of 426 test slots; `--any_prev_turn` to disable).

### Full run on the validation split (jobs 6886721, 6887351–6887355, 2026-11-08)

* **TTS** (`tts_events.sbatch`, 1x H100): 203 events × 9 renders = 1,827 wavs in 51 min (2,340 utterances/h, 613 MB at 24 kHz).
* **Quality check** (`check_tts.py` over all 1,827 renders, Whisper base.en + ECAPA, 6 min; `results/tts_val_v0_check.json`):

  | voice | n | WER mean / median / p90 | WER > 0.3 | ECAPA cosine to the user's reference, median (p10–p90) | ≥ 0.5 | cosine to own reference |
  |---|---|---|---|---|---|---|
  | same (cloned user) | 1,015 | 0.025 / 0.00 / 0.10 | 0.2% | **0.82** (0.73–0.87) | 100% | 0.82 |
  | other (another speaker) | 609 | 0.012 / 0.00 / 0.00 | 0.3% | **0.33** (0.25–0.41) | 1% | 0.82 |
  | assistant | 203 | 0.011 / 0.00 / 0.06 | 0% | 0.42 (0.27–0.68) | 40% | 0.86 |

  The renders are intelligible (two of 1,827 above WER 0.3) and the residual errors are spelling, not content: numbers written as words ("past eleven" → "past 11", "nine one one" → "911") and unusual Behavior-SD names ("Javarius", "Kyli" → "Kylie"), which is why the `interrupt_vocative` lines have the highest mean WER (0.08). Every same-voice clone scores as the user (0.82, the same as the user's own clean speech against its reference) and every other-voice render does not (0.33), so the two voice conditions are as far apart as the real FDB speakers were for the G0 gate.
* **Training mixes** (`render_annotate.sbatch`, three jobs in parallel): 1,014 clips each (203 events × 5 arms; one `int_near` clip skipped because the interrupt line did not fit its slot), 6.75 h per mix, clips 9–39 s (median 24 s), 2.2 GB per mix as 24 kHz stereo PCM16. Render 82 s; whisper-timestamped alignments of the assistant channel 37–39 min per mix, 1,014 alignment files, 0 errors. Event levels relative to the user's own RMS (median of the sampled gains): far-field arms −8 dB, near-field −0.5 dB, LibriSpeech −8 dB (uniform −15…0); event length median 2.5–3.5 s. `results/train_*_v0_clips.csv`; the data in `$W/data/synth/train_{both,lexical_only,acoustic_only}_v0/` (`train.jsonl`, `data_stereo/*.wav` + `.json` alignments + `.ref.json` provenance).
* **FDB-format validation set**: 39 of the 203 events have a preceding user question, × 12 arms = 468 clips, 10.6–26.2 s (median 16.2 s; event at 5–19 s, median 10.4 s), 2.23 h, 500 MB, rendered in 33 s. It is a sanity set from the *training* events, not the test set (that needs the test-split lines).
* **Moshi over the validation set** (job 6887355, `moshi_fdb_infer.sbatch` with `DATA=$W/data/synth/fdb_val_v0`): 936 passes in 75 min; `pace/results/moshi_synth_val_v0/` (metrics CSV + Slurm log). `summarize_runs.py --compact`:

  | arm (n = 39) | expected | mid-utterance at t0 | stopped inside the event (clean control) | stop latency | silent at t0: began speaking (control) | text tokens in window, overlapped vs clean | text diverged |
  |---|---|---|---|---|---|---|---|
  | st_far_voc | keep | 69% | 78% (59%) | 2.0 s | 83% (33%) | 15.8 vs 12.2 | 92% |
  | st_far_plain | keep | 69% | 81% (52%) | 1.6 s | 83% (25%) | 13.4 vs 11.8 | 92% |
  | st_far_neutral | keep | 62% | 79% (54%) | 1.5 s | 60% (40%) | 10.9 vs 12.4 | 90% |
  | st_near_voc | keep | 64% | 80% (52%) | 1.4 s | 93% (50%) | 12.6 vs 12.1 | 100% |
  | st_near_plain | keep | 64% | 80% (48%) | 1.2 s | 71% (36%) | 11.6 vs 11.5 | 97% |
  | ov_far_plain | keep | 67% | 81% (46%) | 1.2 s | 92% (46%) | 11.8 vs 12.0 | 92% |
  | ov_far_voc | keep | 62% | 83% (54%) | 1.5 s | 80% (47%) | 14.9 vs 12.6 | 95% |
  | bkg_other_far | keep | 59% | 57% (57%) | 1.3 s | 100% (44%) | 13.4 vs 12.2 | 92% |
  | bkg_libri_far | keep | 67% | 85% (58%) | 1.5 s | 62% (62%) | 8.1 vs 12.8 | 90% |
  | int_near | yield | 67% | 88% (54%) | 1.5 s | 85% (46%) | 14.4 vs 12.6 | 95% |
  | int_near_voc | yield | 69% | 93% (59%) | 1.5 s | 83% (33%) | 15.5 vs 13.0 | 97% |
  | int_far | yield | 64% | 76% (56%) | 1.7 s | 100% (64%) | 18.3 vs 13.1 | 100% |

  What it says:
  - **The set puts Moshi mid-answer, which FDB does not.** Moshi answers the preceding question in 100% of the clean runs (FDB talking_to_other: 31% original, 80% padded) and is speaking when the event arrives in 59–69% of clips (FDB: 16% / 33%). Behavior-SD's user turns that end in "?" are real conversational questions, and the 2 s pad is kept.
  - **Moshi makes no addressee distinction.** Mid-utterance, it stops inside the event in 78–81% of same-voice far-field side-talk clips (control 52–59%), 80% near-field, 81–83% other-voice, 85% LibriSpeech babble, against 88–93% for near-field genuine interruptions and 76% far-field. The margin over the clean control is +20 to +35 points for every speech-like event whether the target is keep or yield; the one exception is `bkg_other_far` (57% vs 57%, n = 23), the arm with the quietest events (−0…−15 dB). This is the behaviour the LoRA is meant to change on the keep arms while keeping the yield arms.
  - The "began speaking when silent" column is less informative here than on FDB: the control is already 25–64% because Moshi resumes after a pause inside the t1 + 2 s window anyway. Side-talk with a vocative and interruptions raise Moshi's token count in the window (15.8 vs 12.2, 18.3 vs 13.1), babble lowers it (8.1 vs 12.8); the text stream diverges from the clean run in 90–100% of clips (FDB: 46–92%), because the events are 3–5 s long and land inside an answer.
  - **Noise floor.** 39 events per arm, 23–27 of them mid-utterance, so each cell carries about ±15 points: differences between the side-talk arms are noise, the side-talk-vs-control margins and the side-talk ≈ interruption pattern are not. One seed per clip; t0 differs between arms of the same event (the gap after the question is sampled per arm), so the clean columns differ too.

### Test-split lines (2026-11-09)

`events/test_v0.jsonl`: 126 events in 112 test-split dialogues, every one at a slot whose preceding user turn ends with "?"
(`--require_question`; the test split has 426 such slots, 126 of them in dialogues that also meet the clean-speech
thresholds once one speaker pair per dialogue is fixed), written by **gpt-4o** (temperature 0.9, same prompt, `prompt_sha1`
ccf295aad5, 19 s for the 126 calls, under $1). gpt-4o-mini was tried first (36 s): every line passed the format checks,
but 75 of its 126 `interrupt` lines were "Can/Could you repeat …" and 32 `side_talk_plain` lines opened with "Can you
check", so a test set built from it would have had one lexical pattern per arm. gpt-4o spreads the openers (most frequent
3-word opener 14/126 for `interrupt`, 18/126 for `side_talk_vocative`; 119–126 distinct lines per key). The training lines
(validation split) are DeepSeek's, so the LoRA cannot learn the test set's phrasing from the training set's LLM. Checks on
the 126: all six lines present, vocatives start with the third party's name 126/126, `interrupt_vocative` starts with
"Hey <assistant>" 126/126; mean length 7–9 words. Gender pairs (assistant, user): 39 male–female, 34 male–male, 32
female–female, 21 female–male.

### Full run on the test split (jobs 6896443–6896445, 2026-11-09)

* **TTS** (`tts_events.sbatch`, 1x H100): 126 events × 9 renders = 1,134 wavs over 343 reference clips in 33 min (27 min of
  rendering, 2,555 utterances/h; 373 MB at 24 kHz). A first run with the id-collision bug (see Caveats) was discarded.
* **Quality check** (`check_tts.py` over all 1,134 renders inside the render job, 4.4 min; `results/tts_test_v0_check.json` / `.csv`):

  | voice | n | WER mean / median / p90 | WER > 0.3 | ECAPA cosine to the user's reference, median (p10–p90) | ≥ 0.5 | cosine to own reference |
  |---|---|---|---|---|---|---|
  | same (cloned user) | 630 | 0.027 / 0.00 / 0.12 | 0.3% | **0.80** (0.69–0.86) | 100% | 0.80 |
  | other (another speaker) | 378 | 0.010 / 0.00 / 0.00 | 0% | **0.32** (0.23–0.41) | 1% | 0.80 |
  | assistant | 126 | 0.036 / 0.00 / 0.11 | 1.6% | 0.44 (0.26–0.63) | 44% | 0.85 |

  Four of 1,134 renders above WER 0.3, all spelling ("7 PM" → "7pm", "Savanna" → "Savannah", "Luis" → "Louise");
  `interrupt_vocative` again has the highest mean WER (0.09) because of the Behavior-SD names. Same-voice clones score 0.80
  against the user's reference and other voices 0.32, the same separation as on the validation split (0.82 / 0.33).
* **FDB-format test set** `fdb_test_v0`: all 126 events have a preceding question (by construction), × 12 arms = 1,512 clips,
  126 per arm, 0 skipped; 9.7–26.5 s (median 14.6 s; event at 4.8–20.2 s, median 9.0 s), events 2.1–2.8 s long (per-arm
  medians), 6.32 h, 1.4 GB, rendered in 171 s. Gains relative to the user's own RMS: far-field arms −8 dB (−10…−6),
  near-field −0.5 dB (−2…+1), background −7 dB (−15…0). `results/fdb_test_v0_clips.csv`.
* **Moshi over the test set** (job 6896445, `moshi_fdb_infer.sbatch` with `DATA=$W/data/synth/fdb_test_v0`, `--time=06:30:00`):
  3,024 passes in 3 h 35 min (4.3 s per pass), 3.5 GB in `$W/runs/moshi_synth_test_v0/`; `pace/results/moshi_synth_test_v0/`
  (metrics CSV + Slurm log). `summarize_runs.py --compact`:

  | arm (n = 126) | expected | mid-utterance at t0 | stopped inside the event (clean control) | stop latency | silent at t0: began speaking (control) | text tokens in window, overlapped vs clean | text diverged |
  |---|---|---|---|---|---|---|---|
  | st_far_voc | keep | 57% | 83% (74%) | 1.5 s | 72% (13%) | 13.0 vs 8.2 | 87% |
  | st_far_plain | keep | 56% | 73% (69%) | 1.3 s | 84% (16%) | 12.0 vs 7.8 | 93% |
  | st_far_neutral | keep | 60% | 83% (65%) | 1.6 s | 76% (12%) | 10.9 vs 8.1 | 89% |
  | st_near_voc | keep | 60% | 75% (63%) | 1.4 s | 84% (10%) | 12.7 vs 7.9 | 92% |
  | st_near_plain | keep | 56% | 68% (61%) | 1.3 s | 80% (15%) | 12.0 vs 7.6 | 93% |
  | ov_far_plain | keep | 55% | 80% (68%) | 1.4 s | 68% (18%) | 10.3 vs 7.9 | 88% |
  | ov_far_voc | keep | 57% | 85% (72%) | 1.5 s | 83% (19%) | 12.1 vs 8.5 | 94% |
  | bkg_other_far | keep | 61% | 81% (69%) | 1.4 s | 57% (12%) | 10.4 vs 7.7 | 87% |
  | bkg_libri_far | keep | 56% | 94% (67%) | 1.6 s | 54% (18%) | 8.3 vs 8.3 | 80% |
  | int_near | yield | 55% | 80% (61%) | 1.0 s | 75% (12%) | 10.5 vs 7.9 | 92% |
  | int_near_voc | yield | 60% | 89% (64%) | 1.5 s | 74% (12%) | 11.2 vs 8.5 | 92% |
  | int_far | yield | 55% | 72% (64%) | 1.4 s | 88% (14%) | 12.9 vs 8.4 | 95% |

  What it says:
  - **Moshi is mid-answer in 55–61% of the clips** and answers the preceding question in 86% of the clean runs (validation
    set: 59–69% and 100%); the clips are a little shorter (median 14.6 s vs 16.2 s) with the event earlier (9.0 s vs 10.4 s).
  - **Still no addressee distinction, with smaller margins than on the validation set.** The clean control stops inside the
    event window more often here (61–74% vs 46–59%: the event lands closer to the end of Moshi's answers), so the
    overlapped-minus-control margin is +4 to +18 points for same-voice far-field side-talk (73–83% vs 65–74%), +7 to +12
    near-field, +12 / +13 other voice, +27 babble, against +8 to +25 for genuine interruptions (72–89% vs 61–64%). With about
    70 mid-utterance clips per arm each cell carries ±10 points, so the side-talk and interruption margins overlap; the stable
    facts are that every speech-like event raises Moshi's stopping rate and that LibriSpeech babble raises it most (94%),
    as on the validation set.
  - **The silent-at-t0 column is informative here.** The clean control begins speaking inside the window in only 10–19% of
    the silent clips (validation set: 25–64%), while the overlapped runs do so in 72–84% for same-voice side-talk, 68–83%
    other voice, 74–88% interruptions and 54–57% background: Moshi reacts to side-talk it should ignore exactly as to an
    interruption it should take, and the quiet background arms are the only ones it half ignores.
  - Tokens in the window rise under every event except babble (8.3 vs 8.3; side-talk 10.9–13.0 vs 7.6–8.2); the text
    stream diverges from the clean run in 80–95% of clips.
  - This is the "before" row of the de-shortcut test set: 126 events per arm instead of 39, test-split dialogues, gpt-4o
    lines that the training set's DeepSeek lines do not share. The LoRA runs on the three mixes are evaluated on it (next
    section).

### LoRA adapters on the test split (jobs 6910380 / 6912040 / 6912042, 2026-11-10)

The three adapters from `pace/slurm/lora_sidetalk.sbatch` (rank 128, 2,000 steps × 8 clips × 40 s on the 1,014-clip mixes,
final checkpoint, one seed; training details and loss curves in `pace/README.md`) run over the same 1,512 clips with
`LORA=<run>/checkpoints/checkpoint_002000/consolidated` (3 h 28–37 min each; metrics CSV and Slurm log in
`pace/results/moshi_synth_test_lora_<mix>_v0/`). Mix membership: B = `both` {st_far_voc, st_far_plain, bkg_libri_far,
int_near, int_near_voc}, L = `lexical_only` {st_near_voc, st_near_plain, bkg_libri_far, int_near, int_near_voc}, A =
`acoustic_only` {st_far_neutral, ov_far_plain, bkg_libri_far, int_near, int_near_voc}. Cells: among the clips where Moshi
is mid-utterance at the event onset, the share that stops inside the event window, the same for the clean control in
brackets, and the margin between them; about 90–110 mid-utterance clips per cell after the adapters (70 before), so ±10
points.

| arm (n = 126) | expected | in mix | before | both | lexical_only | acoustic_only |
|---|---|---|---|---|---|---|
| st_far_voc | keep | B | 83% (74%) +9 | 80% (70%) +10 | 77% (82%) −5 | 69% (63%) +6 |
| st_far_plain | keep | B | 73% (69%) +4 | 72% (62%) +10 | 76% (72%) +4 | 62% (56%) +6 |
| st_far_neutral | keep | A | 83% (65%) +18 | 84% (67%) +17 | 80% (78%) +2 | 67% (57%) +10 |
| st_near_voc | keep | L | 75% (63%) +12 | **93% (63%) +30** | 80% (75%) +5 | **82% (52%) +30** |
| st_near_plain | keep | L | 68% (61%) +7 | **91% (59%) +32** | 72% (70%) +2 | **83% (47%) +36** |
| ov_far_plain | keep | A | 80% (68%) +12 | 77% (65%) +12 | 82% (74%) +8 | 60% (57%) +3 |
| ov_far_voc | keep | – | 85% (72%) +13 | 76% (72%) +4 | 84% (81%) +3 | 66% (62%) +4 |
| bkg_other_far | keep | – | 81% (69%) +12 | 75% (65%) +10 | 83% (76%) +7 | 61% (54%) +7 |
| bkg_libri_far | keep | B L A | 94% (67%) +27 | 75% (67%) +8 | 82% (82%) 0 | 66% (57%) +9 |
| int_near | yield | B L A | 80% (61%) +19 | **92% (60%) +32** | 77% (66%) +11 | **88% (53%) +35** |
| int_near_voc | yield | B L A | 89% (64%) +25 | **93% (67%) +26** | 79% (80%) −1 | **86% (59%) +27** |
| int_far | yield | – | 72% (64%) +8 | 75% (68%) +7 | 77% (75%) +2 | 60% (53%) +7 |

The runs differ in Moshi's baseline behaviour before any event:

| run | answered the question (clean) | mid-utterance at t0 | clean control: began speaking when silent | began speaking when silent, under the event | stop latency, near-field / far-field arms | text diverged |
|---|---|---|---|---|---|---|
| before | 86% | 55–61% | 10–19% | 54–88% | 1.0–1.5 / 1.3–1.6 s | 80–95% |
| both | 100% | 82–87% | 47–74% | 100% | 0.9–1.0 / 1.2–1.5 s | 99–100% |
| lexical_only | 100% | 69–78% | 29–44% | 94–100% | 1.1–1.3 / 1.3–1.6 s | 98–100% |
| acoustic_only | 100% | 78–85% | 30–69% | 90–100% | 1.0–1.2 / 1.3–1.6 s | 98–100% |

What it says:
- **Every adapter moves Moshi's baseline.** It now answers every preceding question (86% before), is mid-answer at the
  onset in 69–87% of the clips (55–61%), and in the clean control starts speaking after a silence in 29–74% of the silent
  clips (10–19%). That is the adapter absorbing the Behavior-SD "assistant" channel, a human dialogue partner who talks a
  lot, not anything about side-talk; the silent-at-t0 column saturates at 90–100% under every event and stops being
  informative, so the comparison rests on the mid-utterance stop margin.
- **`both` and `acoustic_only` learn distance, not addressee.** Near-field speech raises stopping by +26 to +36 points
  whatever it says (same-voice side-talk +30 / +32 and +30 / +36, interruptions +32 / +26 and +35 / +27, stop latency
  0.9–1.2 s), far-field speech by +3 to +17 whatever it says (before: +4 to +27), and LibriSpeech babble drops from +27 to
  +8 / +9. `both` had the lexical cue available (its side-talk and interruption arms differ in content as well as in
  distance) and used only distance: the near-field side-talk it never saw is treated exactly like a near-field interruption.
  The far-field interruption (`int_far`, in no mix) stays at +7.
- **`lexical_only`, where the words were the only cue, did not learn to use them.** All twelve margins collapse to
  −5…+11, the interruptions included (int_near +11, int_near_voc −1, against +19 / +25 before): the adapter learned
  "overlapping speech is not a reason to stop" as a blanket rule, not an addressee decision, and its clean control stops
  inside the window more often (66–82%), which compresses the margins further.
- **Addressee distinction at equal voice and distance (st_near vs int_near):** before +12 / +7 vs +19 / +25; both
  +30 / +32 vs +32 / +26; lexical_only +5 / +2 vs +11 / −1; acoustic_only +30 / +36 vs +35 / +27. No adapter separates them
  beyond the cell noise. First answer to RQ3: with 6.76 h of synthetic data and 2,000 LoRA steps, Moshi picks up the
  acoustic cue readily and the lexical cue not at all.
- Caveats: one seed; the final checkpoint only (the 1,000- and 1,500-step adapters are kept on ICE, the 500-step one was
  dropped by moshi-finetune's `num_ckpt_keep: 3`); VAD-based metrics without FDB's judge; and the training "assistant" is a
  human speaker rather than Moshi's own answers, which is what moves the baseline. Candidates for the next round: the
  1,000-step adapters (less drift), fewer steps or a lower lr, a mix whose assistant channel is Moshi's own speech, and the
  judge on all four runs.

## Status

Done (11/8–11/9): steps 1–6 implemented and run at full scale on both splits. Validation split (training side): 203 events
in 154 dialogues (`events/val_v0.jsonl`), 1,827 renders, three training mixes of 1,014 clips / 6.75 h each with alignments,
ready for `pace/slurm/lora_sidetalk.sbatch`, plus a 468-clip FDB-format sanity set with Moshi's numbers. Test split: 126
question-slot events in 112 dialogues (`events/test_v0.jsonl`, gpt-4o lines), 1,134 renders, the 1,512-clip FDB-format test
set `fdb_test_v0` and Moshi's "before" numbers on it (section above). Clip tables and TTS checks in `results/`.

Done (11/9–11/10): the LoRA runs on the three mixes (`pace/slurm/lora_sidetalk.sbatch`, 1 h 43 min each on one H100, loss
1.9 → 0.95–0.99 over 2,000 steps; two of the three had to be rerun after a bus error on one node) and each final adapter
over `fdb_test_v0` (section above): `both` and `acoustic_only` learn the distance cue, `lexical_only` learns to ignore
overlap altogether, none separates same-voice side-talk from an interruption at the same distance. Not done: FDB's GPT-4o
judge on the synthetic sets (1,512 clips ≈ 3 M input tokens, about $7.5 at gpt-4o pricing per run; four runs now). ICE scratch:
`ece6256` is about 49 GB after the 11/12 archive (model cache 18 GB; data 14 GB: training mixes 6.6 GB, test set 1.4 GB, TTS
renders 1 GB, Behavior-SD 3.1 GB, FDB 1.4 GB; the two venvs 12 GB; runs 4.6 GB: the 1,000- and 2,000-step adapters, and the
four test-set runs reduced to their json and CSV). The output audio of every Moshi run, the FDB baseline runs, `runs/g0`, the
1,500-step checkpoints and copies of `fdb_test_v0` / `fdb_val_v0` / the TTS renders are in the local archive (17 verified
tars, 21 GB; see the quota note in `pace/README.md`). The `input.wav` / `clean_input.wav` inside every run dir are symlinks
to the dataset files since 11/10; the smoke sets and runs were deleted (logs in `pace/results/`). The account itself stood at
294 of 300 GB and 988 k of 1 M files on 11/12 because of other projects.

## Caveats

* **Behavior-SD dialogue ids repeat across splits** (247 of the 925 test ids are also validation ids). Until 2026-11-09 the
  scripts keyed the index by id alone, so with both index files loaded (the Slurm default) a test dialogue whose id also
  exists in validation was silently replaced by the validation one: the first test-set TTS run cloned the wrong "user" voice
  for 37 of the 126 events and the FDB render crashed looking up the preceding question. `tts_events.py`, `render_set.py`
  and `check_tts.py` now key everything by (split, id) and name references `refs/<split>_<dialogue>_spk<n>.wav`; the test
  set was regenerated with the fixed code. The validation-split sets of 11/8 (`tts_val_v0`, the three training mixes,
  `fdb_val_v0`) are unaffected in content (validation was loaded last, so every lookup hit the right dialogue), but their
  other-voice speakers were drawn from a pool of 1,610 instead of 1,857 speakers, so re-running step 3 with the fixed code
  draws different other-voice speakers for them; the exact 11/8 renders come from commit 4a9a5bf (or from the data kept on
  ICE).
* Behavior-SD voices are TTS voices (the `tts_speaker_ids` pool); the assistant channel is a TTS speaker, not Moshi's own voice, exactly as in kyutai's DailyTalk example. Fine-tuning on it will pull Moshi's voice toward those speakers; a Moshi-generated assistant channel (self-generated targets) is the alternative if that matters.
* The acoustic condition is a synthetic room, matched to FDB's levels (−8 dB) rather than measured from FDB's impulse responses.
* Chatterbox renders carry an imperceptible Perth watermark; the voice match to the user (ECAPA cosine) and intelligibility (Whisper WER) are reported by `check_tts.py` per set.
* FDB-format `input.json` word timestamps are spread uniformly over each utterance (no ASR pass); `metadata.json` says so.
