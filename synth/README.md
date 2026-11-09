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
sbatch --export=ALL,FORMAT=fdb,MIX=all,MAX_PER_ARM=100,EVENTS=$W/synth/events/test_v0.jsonl,TTS=$W/data/synth/tts_test_v0/manifest.jsonl,OUT=$W/data/synth/fdb_test_v0 $W/synth/slurm/render_annotate.sbatch
# 6. Moshi over an FDB-format set (the arms become the task names; ~5 s per clip and pass on an H100), one row per arm:
cd $W/logs && DATA=$W/data/synth/fdb_val_v0 OUT=moshi_synth_val_v0 sbatch $W/pace/slurm/moshi_fdb_infer.sbatch
python -I $W/pace/scripts/summarize_runs.py --compact synth_val=$W/runs/moshi_synth_val_v0/vad_metrics_raw.csv
# 7. LoRA on a mix: pace/slurm/lora_sidetalk.sbatch (see pace/README.md)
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

## Status

Done (11/8): steps 1–5 implemented, smoke-tested and run at full scale on the validation split (section above): 203 events in 154 dialogues (`events/val_v0.jsonl`), 1,827 renders, three training mixes of 1,014 clips / 6.75 h each with alignments, ready for `pace/slurm/lora_sidetalk.sbatch`, a 468-clip FDB-format validation set and Moshi's "before" numbers on it. Clip tables and the TTS check in `results/`.

Not done: the **test-split lines** (`events/test_v0.jsonl`): the DeepSeek account ran out of balance (HTTP 402) right after the validation events, so `tts_test_v0` / `fdb_test_v0` (the real de-shortcut test set) do not exist yet. Any OpenAI-compatible key works (`--env_file <file> --base_url https://api.openai.com/v1 --model gpt-4o-mini`, about 600 calls of ~1 k tokens); then TTS (~50 min) and the FDB render (~1 min). Also not done: the LoRA runs on the three mixes and their evaluation, and the GPT-4o behaviour labels. ICE scratch on this account stands at 275 of 300 GB after these runs (the synth data is about 8 GB); the test set needs about 1.5 GB more, each LoRA run a few GB for checkpoints.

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
