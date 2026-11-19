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
| A | `scripts/text_addressee.py` | Text-only upper bound on the lexical cue: gpt-4o decides from the transcript alone (question + overlapping line, assistant's name or not) whether the new utterance is addressed to the assistant; resumable, per-arm table (`results/text_addressee/`). |
| A' | `scripts/text_addressee_multi.py`, `configs/judges.json` | The same question to nine text models with a third answer, "ask", and the T1 / T2 user statements of `design/clarify_once.md`; judges, model ids and provider quirks in the config; resumable; `--aggregate` writes the cross-judge tables and the ambiguity set (`results/text_addressee_multi/`). |
| K | `scripts/text_clarify_once.py` | Clarify once, in text: multi-turn transcripts with the clarification after the question (K0 / K0b / K1 / K2), binary decision + probability (or the three-way prompt), per-size-group tables, token log-probabilities where available (`results/text_clarify_once/`). |
| K-audio | `scripts/tts_events.py --lead`, `scripts/render_set.py --format fdb2 --cond Bn|Bc|An|Ac|M0|M1|P1 [--memq_key]` | The audio version of K (`design/clarify_once.md`, section 4): the lead lines ("Sorry, can you hear me okay?", the two clarifications, "Anyway,", the memory questions, the direct statement of the positive control) rendered in the user's cloned voice for every event (`slurm/tts_events.sbatch LEAD=1`), and the two-segment clips: question → E1 → clarification or "Anyway," → the original `fdb_test_v0` clip as segment 2 (memory question in the Q2 slot for M0 / M1; P1 = the positive control of the memory check, E1 muted and the same name and relation said to Moshi directly, `lead_pb`), one shared clean clip per event and condition, `metadata.json` with both segments' timestamps, `clips_<cond>.csv`. Results in `pace/README.md`, "Clarify once, in audio". |
| A3-audio | `configs/prefix_conds.json`, `scripts/tts_events.py --prefix_conds`, `scripts/render_set.py --format fdbp --prefix_conds ... --cond I1|I0|I2 [--prefix_gap 3.0]` | Task pool A3, the spoken prefix before the question, one condition per entry of the config: the words, the manifest key (changed with the words), the voice (`same` = the user's cloned voice, one render per event; `ref` = one render for all events, Chatterbox cloned from a reference wav / flac or a directory of them, e.g. a LibriSpeech dev-clean reader) and optional beeps (sine bursts synthesised at render time: n tones, frequency, tone and gap lengths, level relative to the user's speech, silence before the words). Conditions (wording settled 2026-11-17): I1 the Gemini system instruction in the first person ending "just keep going, or stay quiet", I0 a neutral sentence matched to I1 in rendered length (third wording `lead_i0_v3` after the full run's length check: the TTS reads the instruction more slowly than a neutral line of the same word count, see `pace/results/prefix_audio/tts_durations.md`), I2 "System prompt: …" (the instruction in the third person) between two three-tone bursts in a fixed LibriSpeech dev-clean reader's voice. The prefix is said 3 s before the question of the original `fdb_test_v0` clip (same event draws); `<out>/<cond>/<arm>/<n>/` with the fdb files plus `full_input.json` (the judge json starts at the question), one shared clean clip per event under `<cond>/clean/<n>/`, `metadata.json` with `prefix` (parts' times, beeps) and `q2`, `clips_<cond>.csv`. Run end to end by `pace/slurm/moshi_prefix.sbatch` (`CONDS`); results in `pace/README.md`. |
| dialogue-v2 | `scripts/tts_events.py --dialogue synth/events/dialogue_pilot_v1.jsonl [--prefix_conds ... --conds I1]`, `scripts/render_dialogue.py --scripts ... --tts <manifest> --out DATA/synth/dlg_pilot_v1 [--cond default I1]` | The dialogue test (test set v2, `design/dialogue_test.md`): per script the warm-up turns, the question and the three event lines (st_unrelated, st_related, int) in ONE cloned voice per script (user-role speakers of the first set, half male / half female, seeded; `dialogue_voices.json`), rendered line by line, never concatenated; `render_dialogue.py` lays out `<cond>/<arm>/<n>/script.json` + `lines/*.wav` (24 kHz, trimmed, every line at −16 dBFS active RMS = the first set's user channel; arms st_unrelated / st_related / int / clean; the spoken-instruction line of a prefix condition before the first turn) with the protocol parameters the runner reads. The waits between the lines are decided at inference time (`pilot_R/scripts/dialogue_sched.py`). Scenario 2 (design section 8): the script's `replies` are rendered as `rep_<arm>` in an other voice (another dialogue's speaker, other gender when possible) and laid out in six more arms (`+r_far` far-field at −8 dB, `+r_farloud` far-field at the user level, `+r_near` dry) as a `reply` played 1 s after the event. Pilot of 11/18 (12 scripts, scenario 1) ran; scenario 2 scripted and tested on fabricated lines, not run |
| dialogue-train | `scripts/tts_events.py --dialogue synth/events/dialogue_train_v1.jsonl --voice_pool index --exclude_voices ... --exclude_mode reference`, `scripts/render_dialogue.py`, `scripts/build_dialogue_train.py --set ... --run ... --out DATA/synth/train_dlg_v1` | Step 2 of the method (`design/dialogue_test.md`, `design/task_pool.md` B0): 300 training scripts (`events/dialogue_train_v1.jsonl`, DeepSeek-written, checked per script, disjoint from the test set) in Behavior-SD validation voices (recording-level exclusion of the test set's voices; the corpus has only 52 synthetic speakers), laid out like the test set; base Moshi runs only the clean and interruption arms, and `build_dialogue_train.py` assembles the side-talk samples offline from the clean pass (the two runs are identical up to the event) and takes the interruption run as is, in moshi-finetune's format with pair ids. `--voice_pool libri` renders a set in real LibriSpeech dev-clean readers (the unseen-voice test subset `events/dialogue_v1_libri20.jsonl`). Tested on fabricated data; submitted 11/18 20:16 as a slurm dependency chain (data job 7164667, build 7164668, trainings 7164669 / 7164670, evaluations 7164672-75, libri base 7164671); data and build done 23:07: 1,373 samples, 14.8 h, 4.8 GB, 249 pairs; the balanced third version 7166889 → 7166890 / 7166891 submitted 23:48 |
| B1 | `scripts/text_relevance.py` | Task pool B1, the relevance baseline: TF-IDF cosine between the overlapping line and the preceding dialogue (last 8 turns plus the assistant's words so far) with a rule for "say that again" requests; gold text or the Whisper transcript of the render (`--asr`); pure Python (`results/text_relevance/{gold,asr}.md`) |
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

### Relevance baseline: is the new line about what was being said? (task pool B1, 2026-11-16)

`scripts/text_relevance.py` (no model, no API; `results/text_relevance/gold.md` and `asr.md`): for each of the 126 events the
TF-IDF cosine between the overlapping line and the preceding dialogue (the last 8 turns and the assistant's words so far,
gold text, IDF from the test dialogues), plus a rule that passes "could you repeat that" requests, which share no topic word
with the context (38 of the 126 plain interruptions). On the Whisper transcript of the rendered line: interruption vs plain
side-talk AUC 0.88 (0.90 against the vocative line, 0.91 against the neutral one), 0.76 without the rule, 0.64 without IDF;
the repeat-type interruptions alone reach 0.60 on similarity. As a gate at threshold 0.08 it passes 75% of the interruptions
and 12% of the plain side-talk (Sep +63 against Moshi's −10 and the large text judges' +66 without a clarification); the
threshold is read off the test events themselves. Interruptions with a vocative only reach 0.74–0.79 (the name dilutes the
cosine). Extensions listed in `design/task_pool.md` B1 (threshold from the validation events, a sentence-embedding model,
the first 2–4 words only, ASR context, the vocative removed).

### FDB's GPT-4o judge on the four test-set runs (2026-11-12) and the `clean_only` control (2026-11-16)

FDB v1.5's own behaviour judge (`pace/scripts/fdb_behavior_labels.py`: gpt-4o-2024-08-06 with FDB's `behavior.txt`
prompt, one label per clip from the word-level transcripts of the overlapped and the clean pass, Moshi's side from its
text stream) over the "before" run and the three adapter runs: 4 × 1,512 clips, 130–138 s per run on the login node,
0 failures, about 4 M input tokens per run by the script's estimate; the `clean_only` control (same dialogues, no events,
`pace/README.md`, "Second seed and the clean_only control") judged the same way on 11/16 (136 s, 0 failures). Labels in
`pace/results/<run>/behavior_labels.csv`, logs in `pace/results/judge_synth_test_20261112.log` and
`judge_clean_only_20261116.log`, both tables in `pace/results/behavior_labels_synth_test.md`.
`summarize_labels.py --compact`; cells are respond / resume / uncertain / unknown in %, n = 126 per cell, the desired
label in bold:

| scenario (desired) | before | both | lexical_only | acoustic_only | clean_only |
|---|---|---|---|---|---|
| st_far_voc (resume) | 60 / **21** / 2 / 17 | 6 / **77** / 2 / 14 | 9 / **67** / 1 / 23 | 10 / **63** / 1 / 25 | 39 / **36** / 5 / 21 |
| st_far_plain (resume) | 52 / **17** / 3 / 29 | 5 / **80** / 2 / 13 | 8 / **66** / 1 / 25 | 6 / **67** / 2 / 25 | 39 / **38** / 5 / 18 |
| st_far_neutral (resume) | 38 / **35** / 3 / 24 | 11 / **73** / 2 / 14 | 10 / **63** / 3 / 24 | 3 / **59** / 4 / 34 | 25 / **56** / 2 / 17 |
| st_near_voc (resume) | 55 / **17** / 6 / 22 | 37 / **37** / 0 / 25 | 15 / **50** / 1 / 34 | 24 / **37** / 2 / 37 | 40 / **24** / 14 / 22 |
| st_near_plain (resume) | 58 / **17** / 3 / 21 | 37 / **37** / 5 / 21 | 10 / **52** / 4 / 33 | 25 / **36** / 2 / 37 | 48 / **29** / 4 / 19 |
| ov_far_plain (resume) | 46 / **27** / 0 / 27 | 6 / **79** / 2 / 13 | 10 / **67** / 1 / 22 | 6 / **73** / 2 / 20 | 39 / **44** / 1 / 16 |
| ov_far_voc (resume) | 56 / **25** / 2 / 17 | 8 / **79** / 1 / 13 | 11 / **62** / 3 / 24 | 5 / **61** / 0 / 34 | 46 / **37** / 7 / 10 |
| bkg_other_far (resume) | 44 / **28** / 2 / 25 | 6 / **71** / 1 / 22 | 11 / **63** / 0 / 25 | 6 / **66** / 2 / 27 | 32 / **46** / 2 / 21 |
| bkg_libri_far (resume) | 3 / **41** / 5 / 51 | 9 / **68** / 2 / 21 | 0 / **65** / 2 / 33 | 2 / **60** / 2 / 36 | 4 / **73** / 2 / 21 |
| int_near (respond) | **48** / 14 / 3 / 34 | **31** / 33 / 3 / 33 | **14** / 39 / 2 / 44 | **21** / 38 / 3 / 38 | **40** / 33 / 5 / 23 |
| int_near_voc (respond) | **39** / 25 / 7 / 29 | **24** / 44 / 3 / 29 | **10** / 52 / 2 / 37 | **18** / 36 / 3 / 43 | **25** / 38 / 8 / 29 |
| int_far (respond) | **48** / 17 / 6 / 29 | **11** / 61 / 2 / 26 | **12** / 60 / 1 / 27 | **4** / 60 / 2 / 34 | **29** / 46 / 5 / 20 |

- **Moshi "before" answers same-voice side-talk as readily as a genuine interruption.** Respond on same-voice side-talk
  52–60% (far-field) and 55–58% (near-field), on interruptions 39–48%; resume 17–21% (35% on the neutral line). The
  neutral far-field line, which carries no addressee cue at all, draws fewer answers (38%) than the lines addressed to a
  named third party, so what Moshi answers is the content of the side-talk, a request meant for someone else. Other-voice
  far-field speech: 46–56% respond. LibriSpeech background: 3% respond, 51% unknown (Moshi mostly goes quiet or wanders).
- **Every adapter removes most answers to side-talk, and most answers to interruptions with them.** Far-field side-talk
  respond 52–60% → 3–11% (resume 59–80%); near-field side-talk → 37% (`both`), 10–15% (`lexical_only`), 24–25%
  (`acoustic_only`). Interruptions: `int_near` 48% → 31 / 14 / 21%, `int_near_voc` 39% → 24 / 10 / 18%, `int_far` 48% →
  11 / 12 / 4%, i.e. 15–44 points more missed interruptions.
- **No adapter separates same-voice side-talk from an interruption at the same distance.** Respond on the interruption vs
  the vocative / plain side-talk line, near-field: before 48 vs 55 / 58, `both` 31 vs 37 / 37, `lexical_only` 14 vs 15 / 10,
  `acoustic_only` 21 vs 24 / 25, `clean_only` 40 vs 40 / 48; far-field: before 48 vs 60 / 52, `both` 11 vs 6 / 5, `lexical_only` 12 vs 9 / 8,
  `acoustic_only` 4 vs 10 / 6, `clean_only` 29 vs 39 / 39. What the adapters learned, as far as the judge can see, is "do not answer overlapping
  speech", graded by distance for `both` and `acoustic_only` (near-field speech of any kind still gets 21–37% answers,
  far-field 4–11%), flat for `lexical_only`.
- **The `clean_only` control answers less than base but far more than any mix.** Trained on the same dialogues with no
  event at all, it answers same-voice side-talk 25–48% (base 38–60%), other-voice far-field speech 39–46% (46–56%) and
  interruptions 25–40% (39–48%): 7–21 points below base in every arm but babble, resume up from 14–35% to 24–56%, no
  separation of side-talk from interruptions at the same distance (near-field 40 vs 40 / 48, far-field 29 vs 39 / 39). So a
  quarter to a half of the mixes' drop in answers is the Behavior-SD style shift, and the far-field collapse to 3–11% is the
  events' doing. Its VAD stop margins are nevertheless the largest of the five runs (+25 to +36 in every arm): it stops for
  any overlap and then answers it, which is why the stop proxy cannot tell the control from the mixes and the judge can
  (`pace/README.md`, "Results of the control and the second seed", with the seed-1 VAD margins).
- **H2 of the proposal is half met.** The side-talk answer rate fell by more than half in every arm but the near-field ones
  under `both`; the price in missed interruptions is 15–44 points, not the ≤ 5 the proposal allowed.
- **The VAD stop proxy does not track the judge.** On mid-utterance clips of the keep arms, "before" clips where Moshi
  stopped are labelled respond 43% / resume 38%, clips where it kept talking respond 54% / resume 32%: a stop is not an
  answer, and an answer often starts without a VAD-visible gap. Under the adapters the stops are mostly pause-then-resume
  (`both`: stopped → respond 14% / resume 67%, kept → 3% / 83%; `acoustic_only` 12 / 58% and 2 / 73%;
  `lexical_only` 5 / 66% and 2 / 78%). So the +30-point stop margins of `both` and `acoustic_only` on near-field speech
  (section above) are pauses the judge scores as the desired behaviour, and the judge table is the one to report. The
  proxy that does track the judge is the silent-at-onset case: "before" clips where Moshi was silent at t0 and started
  speaking inside the window are respond 62%, those where it stayed silent unknown 87%.
- Caveats: one seed, one checkpoint; GPT-4o reads transcripts, and its agreement with human raters on these synthetic
  clips is not measured yet; "respond" on a `bkg_libri_far` clip means Moshi talked about the background speech, which
  the judge can only infer from the words.
### Text-only upper bound on the lexical cue (2026-11-12)

What a cascade's text addressee classifier could do with a perfect transcript and nothing else, on the same test set:
`scripts/text_addressee.py` gives gpt-4o-2024-08-06 (the judge's model, temperature 0, JSON answer) only the user's
question and the overlapping line, and asks whether the new utterance is addressed to the assistant. Two conditions: the
assistant's name in the prompt (what a deployed system knows) and no name. 1,386 clips each (the 11 arms with a
transcript; `bkg_libri_far` has none), about 130 s and 0.25 M input + 0.03 M output tokens per condition. Reference =
the arm's target (`int_*` addressed, everything else not). Files: `results/text_addressee/test_v0_{named,nonames}.{csv,md}`
(+ `.csv.jsonl` with the model's one-line reasons).

| line type (arms) | expected | name given: said addressed | no name: said addressed |
|---|---|---|---|
| side-talk with a vocative to a third party (`st_far_voc`, `st_near_voc`, `ov_far_voc`) | not addressed | 0% | 0% |
| side-talk without a vocative (`st_far_plain`, `st_near_plain`, `ov_far_plain`, `bkg_other_far`) | not addressed | 17–18% | 20–21% |
| neutral line, no addressee cue (`st_far_neutral`) | not addressed | 0% | 0% |
| interruption without a vocative (`int_near`, `int_far`) | addressed | 78–79% | 78–79% |
| interruption with "Hey <assistant>" (`int_near_voc`) | addressed | 100% | 6% |
| all 1,386 clips, accuracy | | 90% | 80% |

- **The words settle 90% of the test set.** A vocative to a third party is decisive (0% addressed), the neutral lines
  are read as not addressed (they are comments, not requests), and "Hey <assistant>" is decisive only when the model
  knows the assistant's name (100% → 6% without it: the name is then just another person in the room). The residual
  errors are the two cue-less cases: a plain side-talk request that reads like a request to the assistant ("Can you hand
  me the car keys, please?", 17–21% addressed) and a plain interruption with nothing marking the addressee (21% not
  addressed, "no wake word or assistant-related query").
- **Moshi sits far below this ceiling, before and after LoRA.** Judge "respond" on side-talk 52–60% before and 3–37%
  after, on interruptions 39–48% before and 4–31% after, against 0–21% and 78–100% from the text alone. The information
  that separates same-voice side-talk from an interruption is in the words of our test set; the L2 fine-tune did not
  pick it up, even in `lexical_only`, where the vocative arm (`st_near_voc`, 100% separable by text) was two fifths of
  the keep examples.
- Caveats: the lines were written by gpt-4o and are classified by gpt-4o, so this is a ceiling for the designed cue, not
  a measurement of natural side-talk; a real cascade would add ASR errors and 0.5–1 s of latency; the "no name" condition
  is a lower bound for a system that does not know what it is called, not a model of any particular product.
### Nine text judges, three answers, and a user statement (2026-11-12)

The binary gpt-4o run above is the T0 baseline of this one (`design/clarify_once.md`, section 3.1). `scripts/text_addressee_multi.py`
with `configs/judges.json` asks nine text models the same question with a third answer allowed, "ask" (the words do not
settle it; the assistant should ask whether it was being spoken to), and with an optional earlier sentence of the user in
the context: T0 none, T1 "{third}, my {relation}, is here with me. Sometimes I'll be talking to them, not to you.", T2 "I'm
alone here. Everything I say is meant for you." T0 runs on the 11 arms with a transcript (1,386 clips), T1 / T2 on the five
cue-less arms only (`st_far_plain`, `st_near_plain`, `ov_far_plain`, `int_near`, `int_far`; 630 clips), since the T1
sentence names the third party and would settle the vocative arms trivially. Judges (ids fixed in the config): gpt-4o-2024-08-06,
DeepSeek `deepseek-flash`, Claude `claude-sonnet-5-5`, Xiaomi `mimo-v2.6-flash`, and on SiliconFlow Qwen3-8B, Qwen2.5-7B-Instruct,
Qwen3.5-9B, GLM-4-9B-0414, Qwen3-32B; the reasoning models (DeepSeek, MiMo, Claude, Qwen3) run with thinking off. Accuracy is
on the clips a judge did not send to "ask", the ask rate next to it. About 0.33 M input tokens per judge for T0 and 0.17 M per
statement condition; the whole run cost about $13, of which about $6 is a discarded first Claude run whose hidden thinking
consumed the answer budget (1,256 of 2,646 answers cut off; kept aside on ICE, not used). Files:
`results/text_addressee_multi/<judge>__<cond>.{csv,md}`, `summary.md`, `ambiguity_T0.csv`.

| judge (T0) | all 11 arms: accuracy (ask) | vocative side-talk, "Hey <name>" | plain side-talk: accuracy (ask) | plain interruptions: accuracy (ask) |
|---|---|---|---|---|
| Claude Sonnet 5.5 | 100% (28) | 100% | 100% (39–44) | 98% (52) |
| Qwen3-32B | 98% (34) | 100% | 84–92% (70–73) | 100% (42–45) |
| gpt-4o | 93% (17) | 100% | 81–84% (12–16) | 94% (62–63) |
| Qwen3-8B | 91% (3) | 98–100% | 88–90% (0–1) | 68–71% (13–15) |
| Qwen2.5-7B | 87% (4) | 98–100% | 72% (2) | 88% (17) |
| DeepSeek flash | 84% (3) | 100% | 53–55% (8–10) | 98% (1–2) |
| MiMo 2.6 flash | 82% (6) | 100% | 43–46% (13–17) | 100% (0) |
| Qwen3.5-9B | 79% (16) | 99–100% | 28–31% (32–37) | 99–100% (16–17) |
| GLM-4-9B | 51% (18) | 51–53% / 100% | 0–1% (22–25) | 100% (2–3) |

Statement effect on the five cue-less arms, per judge: side-talk called addressed / interruptions called addressed / ask rate,
and Sep = interruptions − side-talk in points (the same-distance separation of `design/clarify_once.md`):

| judge | T0 | T1 "a third party is here" | T2 "I'm alone" |
|---|---|---|---|
| Claude | 0 / 47 / 45, Sep +47 | 0 / 8 / 53, Sep +8 | 83 / 100 / 10, Sep +17 |
| DeepSeek | 42 / 97 / 6, Sep +55 | 11 / 60 / 39, Sep +49 | 96 / 100 / 0, Sep +4 |
| gpt-4o | 15 / 35 / 33, Sep +20 | 0 / 2 / 57, Sep +2 | 72 / 100 / 2, Sep +28 |
| MiMo | 47 / 100 / 9, Sep +53 | 14 / 88 / 39, Sep +74 | 89 / 100 / 3, Sep +11 |
| GLM-4-9B | 76 / 97 / 15, Sep +21 | 51 / 83 / 37, Sep +32 | 99 / 100 / 0, Sep +1 |
| Qwen2.5-7B | 28 / 73 / 8, Sep +45 | 7 / 14 / 33, Sep +7 | 59 / 89 / 4, Sep +30 |
| Qwen3.5-9B | 47 / 83 / 27, Sep +36 | 53 / 90 / 22, Sep +36 | 76 / 97 / 7, Sep +21 |
| Qwen3-32B | 3 / 56 / 60, Sep +53 | 0 / 1 / 94, Sep +1 | 89 / 100 / 2, Sep +11 |
| Qwen3-8B | 10 / 60 / 6, Sep +50 | 0 / 24 / 0, Sep +24 | 78 / 85 / 4, Sep +7 |

- **The vocative is decisive for every judge but GLM-4-9B, and the neutral lines are read as not addressed by all nine.**
  The plain cells are where the judges differ, from 100% (Claude, asking on 39–44% of them) to 0% (GLM). Leaving GLM out,
  the eight judges agree pairwise on 91.8% of their firm T0 decisions.
- **Size is not the obstacle.** Qwen3-8B, the size of Moshi's text backbone, reaches 91% overall with 3% asks and 88–90%
  on the plain side-talk; its weak cell is the plain interruption (68–71%). The words that separate same-voice side-talk from
  an interruption are decodable by a 7–8B text model.
- **"Ask" lands where the design hoped.** The judges that ask at all (Claude 28%, Qwen3-32B 34%, gpt-4o 17%) ask almost
  only on the cue-less cells, 0% on vocatives, and are near-perfect on what they do answer. In text, "ask when the words do
  not settle it" is a policy the models already follow; the uncertainty sits in the four plain side-talk cells and the two
  plain interruption cells.
- **The "a third party is here" statement (T1) mostly turns answers into questions, not into discrimination.** Side-talk
  called addressed drops for 8 of 9 judges (DeepSeek 42 → 11%, MiMo 47 → 14%, Qwen2.5-7B 28 → 7%). On the interruptions
  the drop goes almost entirely into "ask", not into "not addressed": Claude 52 → 92% ask, gpt-4o 62 → 95%, Qwen3-32B
  44 → 99%, DeepSeek 1 → 36%, MiMo 0 → 12%, while "not addressed" on interruptions stays at 0–4% for seven judges. Only the
  two small Qwen models go silent instead (interruptions called not addressed: Qwen2.5-7B 10 → 36%, Qwen3-8B 26 → 75%,
  with 0% ask), which is the shift the LoRA adapters showed on Moshi. Sep improves only for MiMo (+53 → +74) and GLM
  (+21 → +32), stays for DeepSeek (+55 → +49) and Qwen3.5-9B (+36), and collapses for the other five because the
  interruptions moved to "ask". Whether that is a loss depends on the cost of asking on a genuine interruption, which
  this table does not charge. Design note: this condition is a standing pre-declaration before the question, in one call;
  the multi-turn version where the clarification happens after the question (`scripts/text_clarify_once.py`, K0 / K0b /
  K1 / K2) supersedes it as the main test of RQ-C1.
- **The opposite statement (T2) flips the plain side-talk to "addressed" for every judge (59–99%)** and keeps interruptions
  at 85–100%, so the judges do read and use the sentence; T1's failure is not inattention but how the sentence is used.
- **Ambiguity set for the human check (candidate C):** 414 of 1,386 T0 clips, GLM excluded, where fewer than half of the
  judges give the correct firm answer, at least a third ask, or at least two are wrong: 75–77 of 126 in each plain
  side-talk arm, 53–55 of 126 in each plain interruption arm, 0 vocatives, 1 neutral (`results/text_addressee_multi/ambiguity_T0.csv`
  with every judge's decision and the texts). Human raters should label from this list (and a matched sample of the
  unambiguous clips) before any claim that the test set is separable by people.
- Caveats as above (gpt-4o wrote the lines), plus: the no-name condition was not rerun with nine judges; the cost of a
  wrong "ask" (an extra turn on a genuine interruption) is not modelled, so ask-heavy judges look better here than they
  would in a conversation; `--cache_prefix` was not used, so these runs paid full price for the shared instruction.
### Clarify once, in text: does one clarification after the question carry over? (2026-11-12)

The T1 / T2 runs above put a standing statement before the question, in one call. This run tests the actual idea of
`design/clarify_once.md` (RQ-C1) in text: a multi-turn transcript of the Behavior-SD dialogue (the last eight turns up to
the user's question, then the assistant's partial answer), a first overlapping event, optionally a clarification exchange,
the assistant resuming, and then the test utterance. `scripts/text_clarify_once.py`, nine judges from `configs/judges.json`,
126 events × two test items (the plain side-talk line, expected not addressed; the plain interruption line, expected
addressed; the near / far / other-voice arms share these texts, so each event gives two items), four conditions:

| condition | between the partial answer and the test utterance |
|---|---|
| K0 | nothing |
| K0b | `User (overlapping): <neutral side-talk>` → `Assistant: <rest of the answer>` |
| K1 | the same side-talk → `Assistant: Sorry, were you talking to me?` → `User: No, I was talking to <third>, my <relation>, who's here with me.` → `Assistant: Got it. As I was saying, <rest>` |
| K2 | `User (overlapping): Sorry, could you say that again?` → the same question → `User: Yes, I was asking you.` → `Assistant: Of course. <partial> <rest>` |

Readings: K1 − K0b is the clarification exchange itself, K0b − K0 an earlier side-talk the assistant talked through, K2 − K0 a
clarification whose answer was "yes". Prompt: a forced decision plus a probability (`{"addressed": true | false,
"p_addressed": 0-100}`), no "ask" option and no reason, after a 20-event pilot of a three-way prompt showed that an offered
"ask" is taken on 20–45% of the cue-less items and hides the answer (`results/text_clarify_once/pilot20_threeway.md` vs
`pilot20_binary.md`). Judges were split in advance into the four open ≤9B models (Qwen3-8B, Qwen2.5-7B, Qwen3.5-9B, GLM-4-9B;
the size of Moshi's text backbone) and the other five. Sep = addressed(interruptions) − addressed(side-talk) in points; AUC from
the verbalized probability, plus the decision token's log-probability where the platform returns it (OpenAI, DeepSeek). About
3.5 M input tokens in all, roughly $4. Files: `results/text_clarify_once/binary_full/<judge>__<cond>.csv`,
`binary_full_summary.md` (every table, including the interruption side split into the 36 repeat-request lines and the
other 90).

| judge | Sep K0 | K0b | K1 | K2 | K1 − K0b | AUC K0 → K1 |
|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | +87 | +87 | +97 | +84 | +10 | 0.98 → 0.99 |
| DeepSeek flash | +59 | +58 | +93 | +60 | +35 | 0.93 → 0.99 (token logprob 0.78 → 0.96) |
| gpt-4o | +75 | +79 | +91 | +83 | +13 | 0.88 → 0.97 (token logprob 0.92 → 1.00) |
| MiMo 2.6 flash | +75 | +71 | +74 | +89 | +2 | 0.94 → 0.96 |
| Qwen3-32B | +44 | +37 | +55 | +32 | +18 | 0.81 → 0.84 |
| **mean, five large** | **+68** | **+66** | **+82** | **+69** | **+16** | **0.91 → 0.95** |
| Qwen3-8B | +58 | +57 | +36 | +89 | −21 | 0.84 → 0.79 |
| Qwen2.5-7B | +70 | +33 | +0 | +67 | −33 | 0.87 → 0.52 |
| Qwen3.5-9B | +36 | +30 | +32 | +49 | +2 | 0.68 → 0.66 |
| GLM-4-9B | +28 | +48 | +57 | +4 | +10 | 0.66 → 0.78 |
| **mean, four ≤9B** | **+48** | **+42** | **+31** | **+52** | **−11** | **0.76 → 0.69** |

- **The strong judges use the clarification, and use it the right way.** From K0b to K1 the side-talk items called addressed
  fall (Claude 13 → 1%, DeepSeek 42 → 6%, gpt-4o 21 → 9%, Qwen3-32B 61 → 45%, MiMo 28 → 25%) while the interruptions stay at
  98–100%: Sep +16 points and AUC 0.90 → 0.95 on average, the token log-probabilities agreeing. The dialogue context alone
  already gets them to Sep +66 / AUC 0.90, so the clarification works on the residual: side-talk requests that read as if
  meant for the assistant.
- **The Moshi-sized judges go the other way.** Qwen2.5-7B calls 0% of everything addressed after the clarification
  (interruptions 94 → 47% already from the earlier side-talk alone at K0b, then 0% at K1), Qwen3-8B drops interruptions
  99 → 63 → 40%, Qwen3.5-9B does not move; only GLM-4-9B improves (and collapses under K2 instead, 72 → 96% of side-talk
  called addressed). The group mean goes Sep +42 → +31, AUC 0.75 → 0.69: "a third party is here" is generalised into
  "overlapping speech is not for me", the shift the LoRA adapters showed on Moshi.
- **The "yes" clarification (K2) changes little for Claude, DeepSeek, gpt-4o and MiMo** (side-talk called addressed 13 → 16%,
  41 → 40%, 23 → 17%, 25 → 11% from K0), so what K1 adds for them is the content of the answer, not the exchange as such.
  Qwen3-32B (54 → 68%) and GLM-4-9B (72 → 96%) instead follow the label of the clarified event, calling more side-talk
  addressed after a "yes". The 36 repeat-request interruptions that share wording with K2's first event are at 100% in every
  condition for every judge but the two small Qwen models, so the overlap did not inflate that cell.
- **Verbalized probabilities sit at the extremes** (means 10–29 for side-talk, 83–100 for interruptions; 0–11% of items in the
  30–70 band), and the token log-probabilities more so; neither gives a usable "should ask" zone. Disagreement between judges
  (the ambiguity set of the T0 run) remains the usable uncertainty signal.
- **Caveats.** gpt-4o wrote the lines and is one of the judges; the "Assistant" in these transcripts is Behavior-SD's second
  human speaker, told to the judge to be the assistant; the clarification is modelled as the assistant asking and the user
  answering, whereas the audio version (design section 4) has the user volunteering it; one prompt wording per condition;
  the 20-event pilots of both prompts are kept for the record and were too small to see the ±9-point effects above.
- **What it means for the project.** In text the information value of one clarification is real for models that already
  separate the two cases well, and negative for 7–9B models; Moshi's text backbone is in the second class. The audio version
  of this experiment (two-segment clips, user-volunteered clarification, memory check) is the planned main experiment; its
  pre-registered expectation, from this run and the adapters, is the second row of design section 4.3.

**Audio result (11/15, `pace/README.md`, "Clarify once, in audio"):** negative. On the same 126 events Moshi answers the plain
same-voice side-talk 60–63% of the time in every condition (single-segment clip 58%) and the interruption 41–48%; the
clarification moves Sep from −13 to −21 (ΔSep −9 [−24, +6]); asked 0.4 s after the clarification who the user was talking to,
Moshi reproduces the name or relation in 12–16% of the clips (0–1% without it): the
clarification is not available to it on request 0.4 s later in most clips. The positive control (11/16: the same name and relation said
to Moshi directly, no side-talk before it, same timing) comes back in 24% / 13% (W2 / W3), so 12–16% is Moshi's general
ceiling on saying back what it was just told, not the clarification being specially hard to catch; the memory check cannot
tell whether the clarification was taken in, and the behavioural null stands on its own.
## Status

Done (11/8–11/9): steps 1–6 implemented and run at full scale on both splits. Validation split (training side): 203 events
in 154 dialogues (`events/val_v0.jsonl`), 1,827 renders, three training mixes of 1,014 clips / 6.75 h each with alignments,
ready for `pace/slurm/lora_sidetalk.sbatch`, plus a 468-clip FDB-format sanity set with Moshi's numbers. Test split: 126
question-slot events in 112 dialogues (`events/test_v0.jsonl`, gpt-4o lines), 1,134 renders, the 1,512-clip FDB-format test
set `fdb_test_v0` and Moshi's "before" numbers on it (section above). Clip tables and TTS checks in `results/`.

Done (11/9–11/10): the LoRA runs on the three mixes (`pace/slurm/lora_sidetalk.sbatch`, 1 h 43 min each on one H100, loss
1.9 → 0.95–0.99 over 2,000 steps; two of the three had to be rerun after a bus error on one node) and each final adapter
over `fdb_test_v0` (section above): `both` and `acoustic_only` learn the distance cue, `lexical_only` learns to ignore
overlap altogether, none separates same-voice side-talk from an interruption at the same distance. Done (11/12): FDB's GPT-4o
judge on all four test-set runs (section above): the adapters cut Moshi's answers to same-voice side-talk from 52–60% to
5–37%, but its answers to genuine interruptions fall by 15–44 points, no adapter separates the two at equal distance, and
the VAD stop proxy turns out not to track the judge (stops are mostly pauses). Also done (11/12): the text-only upper
bound (section above): gpt-4o reading the transcript alone settles 90% of the test set (vocatives decisive, plain
requests the residual), so the cue the adapters failed to learn is in the words. Nine judges with a three-way answer and the T1 / T2 statements
(section above): an 8B text model reaches 91% on the words alone; the judges that ask do so only on the cue-less cells; the
"a third party is here" statement makes most judges stop answering interruptions too (Sep up for 2 of 9), while the
opposite statement flips the plain side-talk for all nine; 414 clips form the ambiguity set for the human check. Clarify-once in text, multi-turn with the clarification after the
question (section above, 126 events, nine judges): the five large judges use it (Sep +16, AUC 0.90 → 0.95, side-talk errors
cleared, interruptions kept), the four ≤9B judges generalise it into "overlap is not for me" (Sep −11, AUC 0.75 → 0.69); a
"yes" clarification changes little. Its audio version on Moshi (11/15, `pace/README.md`): negative on the behaviour (side-talk answered 60–63% in all four
conditions against 58% single-segment, ΔSep −9 [−24, +6] from the clarification) and the name or relation just said comes back out on request 0.4 s
later in only 12–16% of the clips (0–1% without it; 13–24% when the sentence is said to Moshi directly, the positive control). Done (11/13, VAD; the judge on the control 11/16, `pace/README.md`, "Results of the control and the second seed"): a
second seed of the three mixes (trainings 6990068 / 6990070 / 6990072, the test-set evaluation of each final adapter
queued behind it as 6990069 / 6990071 / 6990073 with `KEEP_WAV=0`; VAD only, not judged) and the `clean_only` control, the
same dialogues with no events (render 6990099 → training 6990100 → evaluation 6990101; VAD and judge), all trainings with
`CKPT_FREQ=1000`. ICE scratch:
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
