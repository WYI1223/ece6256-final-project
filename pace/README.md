# PACE-ICE: moshi-finetune environment, LoRA smoke test, Moshi runs on FDB v1.5

Scripts for running Moshi work on PACE-ICE. First used 2026-11-08 (account wsun377); every teammate
can run the same scripts under their own account, everything lives under `~/scratch/ece6256`.

| file | what |
|---|---|
| `setup_env.sh` | One-time: Python 3.11.9 venv in `~/scratch/ece6256/envs/moshi-ft`, clone of kyutai-labs/moshi-finetune, `pip install -e .` (torch 2.6.0+cu124, moshi 0.2.13, sphn 0.2.1). Applies `patches/` first. ~8 min on a login node |
| `download_assets.sh` | Network only: `kyutai/moshiko-pytorch-bf16` (15.8 GB, public) into `~/scratch/ece6256/hf`, plus 8 stereo dialogues from `kyutai/DailyTalkContiguous` (CC BY-SA 4.0) as a tiny training set, with `smoke.jsonl`. ~4 min |
| `configs/lora_smoke.template.yaml` | moshi-finetune config: LoRA rank 128 / scaling 2 as in the proposal, 10 steps, batch 2, 30 s clips, adapter checkpoint at step 10 |
| `slurm/lora_smoke.sbatch` | 1x H100, 8 CPUs, 64 GB, 1 h. Fills the template, runs `torchrun --nproc-per-node 1 -m train`, lists the run dir |
| `patches/pr22-sphn-cuda-visible-devices.diff` | Upstream PR #22 (open): loosens `sphn==0.1.12` to `>=0.2,<0.3` and makes `CUDA_VISIBLE_DEVICES` optional |
| `slurm/moshi_fdb_infer.sbatch` | Moshi baseline on FDB v1.5: runs `pilot_R/scripts/run_moshi_offline.py` over the 4 scenarios (overlapped input and clean input), then `scripts/vad_metrics.py`. `LIMIT=3` for a test, default all 499 clips. 1x H100, 4 h limit. For a `synth/` FDB-format set pass `DATA`, `OUT` and `TASKS` (the arm names), and `--time=06:30:00` for the 1,512-clip test set. `LORA=<checkpoint>/consolidated` runs Moshi with a moshi-finetune adapter (`run_moshi_offline.py --lora_weight/--config_path`, fused into the weights at load); `KEEP_WAV=0` deletes every wav under `raw/` after the metrics (the json the judge reads and the CSV stay; 60 MB instead of 2.2 GB per test-set run) |
| `scripts/vad_metrics.py` | Turn-taking metrics without API or ASR: Silero-VAD segments of input/output (speaking at event start, stopped in event, onset in window, speech after event) plus Moshi's own text stream (divergence time vs the clean run, text tokens in the event window). Per-clip CSV + per-task summary |
| `scripts/show_moshi_text.py` | Prints what Moshi said in a run folder with 80 ms frame timestamps (overlapped vs clean) |
| `scripts/moshi_text_to_fdb_json.py` | Writes `output.json` / `clean_output.json` in FDB's transcript format from Moshi's text stream, so FDB's `evaluate.py --task behavior` (GPT-4o judge) can run without Parakeet ASR. `--cut_to_q2` keeps only the words from the second question of a two-segment (`fdb2`) clip, so the judge sees the second segment alone; the full transcripts go to `output_full.json` / `clean_output_full.json` |
| `scripts/make_padded_fdb.py` | Copies an FDB folder with N s of silence prepended to the user channel and every timestamp shifted (the `v1_5_pad2` variant) |
| `scripts/g0_gate_fdb.py` | G0 identity gate (portable copy of `pilot_R/scripts/g0_gate.py`): ECAPA cosine per 0.5 s window against the user's pre-event speech, windows below the threshold zeroed, same-length wavs for `input.wav` and `clean_input.wav`, plus `windows.csv` / `clips.csv` / `summary.json` |
| `slurm/moshi_fdb_g0.sbatch` | Moshi + G0: runs the gate (GPU, ~2 min), then Moshi on the gated overlapped input and on the gated clean input, then transcripts and metrics. `DATASET=v1_5_pad2 OUT=moshi_fdb_g0_pad2`, 1x H100, about 1 h 25 min for all clips |
| `scripts/summarize_runs.py` | Per-task summary of one or more `vad_metrics_raw.csv` files side by side (the tables below); pure stdlib, `--md` prints Markdown with one column per run, `--compact` one row per task (for the 12 `synth/` arms) |
| `set_openai_key.sh` | Interactive one-time key setup on ICE: `ssh -t pace bash scratch/ece6256/pace/set_openai_key.sh` prompts for the OpenAI key (hidden input), writes `~/scratch/ece6256/configs/openai.env` (mode 600) and checks it against `api.openai.com/v1/models` without printing it |
| `scripts/summarize_labels.py` | Label distribution of one or more `behavior_labels.csv` side by side, desired label marked; `--md` prints Markdown (`results/behavior_labels_all_runs.md`); `--compact` one row per task with respond / resume / uncertain / unknown in % (the twelve synthetic arms and their desired labels are known too; `results/behavior_labels_synth_test.md`) |
| `scripts/fdb_behavior_labels.py` | FDB's behaviour judge over one of our runs (`evaluation/eval_behavior.py`'s prompt, labels C_RESPOND / C_RESUME / C_UNCERTAIN_HANDLING / C_UNKNOWN): the default `--judge gpt4o --runs 1` is FDB's pipeline unchanged (gpt-4o-2024-08-06, seed 1, `content_tag.json`, `behavior_labels.csv`); `--judge <name of synth/configs/judges.json> --runs N` calls the same prompt through that judge's endpoint N times and keeps every pass (`content_tag.<judge>.<run>.json`, `behavior_labels.<judge>.<run>.csv`; GPT-4o passes >= 2 use seed = run). Resumable, never re-bills an existing pass; keys from `--env_file` (ICE `configs/*.env`, the repo `.env`), stripped from error texts |
| `scripts/judge_panel.py` | The judge panel (task pool C3): within each judge over its passes (raw agreement, Krippendorff's alpha, Fleiss' kappa; four-class and Respond-vs-rest), between judges (raw agreement, Cohen's kappa, Fleiss' kappa over all), the panel's majority label and its agreement with GPT-4o's original labels, Respond and Sep per cell under every judge, the panel and the binary vote (two-seat panels: no majority, the panel columns are left out), and per clip `binary_votes` and `respond_share` with three nested dispute tiers (`binary_tie` ⊂ `contested` ⊂ `any`). The human sheet, one `sheet.csv` per run with a `flag` column, three groups in order: `resume_int` (`--include resume_int`: interruption clips whose panel majority is Resume, agreed or not, `--n_resume_int` caps it), `agreed_sample` (30 random fully-agreed clips), `disputed` (the `--dispute` tier, default contested, not already in the sheet, 2:2 ties first); every pass's label kept, audio paths relative to `--input_root` / `--output_root` with `--input_name` / `--output_name` (Gemini: `input_sent.wav`), the roots, judges and counts in `sheet_meta.json`, missing files counted on stderr. Misspelt labels folded and counted; a missing (judge, pass) left out of that judge's majority; `--exclude` drops a judge |
| `scripts/stream_tar.sh`, `scripts/xfer_ice.sh` | Archiving finished runs off ICE: `stream_tar.sh <reldir> [exclude-glob]` on ICE writes a tar of the regular files under a directory to stdout (symlinks skipped) and its md5 + file count to stderr; `xfer_ice.sh [items.txt]` (local Git Bash) pulls each listed directory through ssh into `$DEST`, verifies md5 and count, marks `*.tar.ok`, logs to `transfer.log`. Used for the 11/12 archive (quota note below) |
| `configs/lora_sidetalk.template.yaml`, `slurm/lora_sidetalk.sbatch` | The real LoRA runs on a `synth/` training set: rank 128 / scaling 2, 2,000 steps, batch 8, 40 s windows (the clips are 9–39 s, so one window per clip), lr 2e-6 (kyutai's example values otherwise; `STEPS/BATCH/DUR/LR/SEED` env overrides), adapter checkpoint every 500 steps (moshi-finetune keeps the last three, so the 500-step one is dropped at the end), 1x H100, 8 h limit. Filled config and filtered clip list in `configs/<name>_s<seed>_<jobid>.{yaml,train.jsonl}`, run in `runs/<name>_s<seed>_<jobid>/` (train.py creates it and refuses an existing one); `CKPT_FREQ=1000` keeps only the 1,000- and 2,000-step adapters (1.5 GB per run) |
| `slurm/moshi_clarify_audio.sbatch` | The clarify-once audio run (`design/clarify_once.md`, section 4): Moshi over one condition of a two-segment `fdb2` set (`COND=Bn|Bc|An|Ac` → tasks `st_near_plain int_near clean`, `COND=M0|M1|P1` → `mem`), the per-event clean outputs linked into the arm dirs, `moshi_text_to_fdb_json.py --cut_to_q2`, `vad_metrics.py`, `KEEP_WAV=0`, `memory_check.py` for the M / P1 conditions; `DATA` / `OUT` as for `moshi_fdb_infer.sbatch`. 1x H100, 50–58 min for 252 clips (`--time=02:30:00`), 15–17 min for a 126-clip memory set |
| `slurm/clarify_poscontrol.sbatch` | The positive control of the memory check (condition `P1`, section below): one job that renders the direct statement `lead_pb` of every event (`synth/scripts/tts_events.py --lead`, chatterbox venv), builds `P1` into the W2 and W3 sets (`render_set.py --format fdb2 --cond P1 --memq_key lead_memq2|3`), runs Moshi over both and scores them (`memory_check.py`, `clarify_pilot_check.py --arms mem --csv`). Chained into one job because the per-user limits on submitted jobs (50) and running GPU-minutes (1920) were full. 1x H100, about 50 min (TTS 12.5, render 2, inference 20 + 12.5) |
| `scripts/clarify_pilot_check.py` | Sanity checks of a two-segment run: share of clips where Moshi is talking when the second question starts, mid-utterance when E2 starts, judge json cut at Q2 for every clip; `--show N` prints what Moshi said after E1 / during the clarification / after E2; `--csv` writes one row per clip (flags and those texts) for the summary script; on the prefix clips of task pool A3 (metadata `prefix` instead of `first_segment`) the same checks at the question and the event plus talking when the prefix starts, words during it and Moshi's text between the prefix and the question, the words of the answer under way at the event, the clean pass's answer to the question, whether Moshi said the instruction back (`--prefix_conds` for the condition's echo words) and the prefix length as played |
| `scripts/memory_check.py` | M0 / M1 / P1 memory metric: string match of the third party's first name (whole word) or the relation's head word in Moshi's text after the memory question; per-clip CSV with the answer, rates printed |
| `scripts/clarify_once_summary.py` | The tables of the clarify-once audio section below: judge labels per condition and arm, Sep and the paired contrasts with event bootstraps, Respond stratified by mid-utterance at E2 / talking at Q2, first-segment reactions, memory rates with the P1 positive control (`results/clarify_once_audio/summary.md`) |
| `slurm/moshi_prefix.sbatch` | Task pool A3, the spoken instruction before the question: one chained job (the prefix lines of the conditions rendered by `synth/scripts/tts_events.py --prefix_conds`, the user's cloned voice per event or one shared reference voice → `render_set.py --format fdbp` per condition → a tar of the set with the clean clips dereferenced, for the Gemini row → Moshi over both conditions, the arms and the shared clean clip, clean outputs linked, transcripts cut to the question for the judge, VAD metrics, clip checks; wavs deleted). `LIMIT=10` for the pilot, `CONDS` for the conditions (default `I1 I0`), `GAP` for the prefix-to-question gap (3.0 s), `SKIP_TTS` / `SKIP_RENDER` to reuse what exists; after the TTS step it compares the median rendered lengths of the `DUR_CHECK` conditions and stops (exit 3) when they differ by more than `MAX_DUR_DIFF` (1 s) unless `FORCE=1`. Pilot 11/17 (17 min), full run 11/17 evening (jobs 7150959, stopped at the length check, and 7151411) |
| `scripts/prefix_summary.py` | The tables of the A3 run: judge labels per condition and arm, one block per label file (so the panel's judges can be read side by side; FDB's four classes or `dialogue_judge.py`'s five, RESPOND = respond and the other four kept as counts; `--majority` adds the per-clip majority over the files), Sep and the paired I1 − I0 contrast with event bootstraps (the single-segment run as an optional reference row), Respond stratified by mid-utterance at the event, by talking at the question and by whether the clean pass answered the question at all, what Moshi did with the prefix (acknowledgement after it, words during it, talking when the question arrives), and the readings beyond the judge (mid-utterance at the event, answer length, echo of the instruction, the prefix length as played with its I1 − I0 paired difference) |
| `scripts/prefix_tts_durations.py` | Rendered length of every prefix wording in the TTS manifest: words, lines, median / mean / range, words per second, the length as played with beeps and gap, and the per-event paired difference against I1 with an event bootstrap; the stop rule of `moshi_prefix.sbatch` in table form, kept as a reading (the owner's request: the time an instruction costs). Standard library only; `results/prefix_audio/tts_durations.md` |
| `slurm/moshi_dialogue.sbatch` | The dialogue test (test set v2, `design/dialogue_test.md`): one chained job, TTS of the scripts' user lines (`synth/scripts/tts_events.py --dialogue`) → layout (`synth/scripts/render_dialogue.py`) → tar for the Gemini side → Moshi over the four arms with the segment scheduler (`pilot_R/scripts/run_moshi_offline.py --dialogue`) → `dialogue_checks.py`. `CONDS` ("default", add `I1` for the spoken instruction before the warm-up), `HOLD` (H) or `HOLDS="0.5 1.0 2.0"` (one Moshi pass per H on the same audio, for the pilot), `MAX_WAIT`, `LIMIT`, `REPLY_ARMS` / `NO_REPLY` / `ARMS=none` (the six scenario-2 arms, design section 8), `SKIP_TTS` / `SKIP_RENDER`; ASR words and checks after each pass; wavs kept. Pilot: 12 scripts × 4 arms × 3 H = 144 clips, about 50 min H100 with the TTS. Debug run of 11/17 (job 7152757) below; the pilot waits for the owner's go |
| `scripts/dialogue_asr_words.py` | ASR words for the dialogue test: output.wav of every clip through the Gemini side's aligner (`gemini/scripts/gemini_to_fdb.py`: voiced stretches transcribed one by one with word timestamps; faster-whisper, or openai-whisper base.en on ICE's moshi-ft venv) → `model_words_asr` in timeline.json and `output_asr.json`; the text-stream words stay in `model_words`. One source of words for both systems, and it recovers the letters Moshi's text stream drops after apostrophes ("Let' get started" → "Let's get started") |
| `scripts/dialogue_checks.py` | Validity checks and cost readings of a dialogue-test run from the per-clip `timeline.json` of either runner: talking when the event starts, the full 10 s tail recorded (still talking at the end is a column, not a failure), not talking through the question (voiced for more than half of it), clean pass answered (1 s or more of speech) / "not in the situation" (rough regex on the words; the judge decides) / 20 s cap, answer latency, gap after the event, speech seconds and words in the 10 s after it, clean answer length, instruction and wait lengths; readings rest on the voiced spans, the word-level ones join when `model_words` is filled (Moshi: text stream; Gemini: Whisper). One CSV row per clip, a markdown summary per arm and per script. Standard library only |
| `scripts/dialogue_judge.py`, `prompts/dialogue_behavior_v1.txt` | The behaviour judge of the dialogue test (coordinator, 11/18; the owner's line: the judges read timestamped text, no GPT-4o seat): each clip is laid out as the two-sided transcript with times (the user's lines with start / end, the assistant's speech cut into utterances at 0.7 s gaps and at the event, the assistant's words with their start times from 3 s before the event, and the clean pass's answer as REFERENCE) and labelled five ways, RESPOND / CONTINUE / STOP / CLARIFY / OTHER, plus `noted_not_for_me` and `went_back`. `--format dialogue` reads both runners' timeline.json (`model_words_asr` first); `--format fdb --data_root` reads the first set's and A3's clips (metadata.json, output_full.json, clean_output_full.json, `--tail_s 3`). `--dump` writes the transcripts without any API call; `--judge <name> --passes N` uses `synth/configs/judges.json` (key from the environment or the repo `.env`, never printed) and writes `behavior.<judge>.<pass>.csv` (arm, n, label, ...), resumable |
| `scripts/dialogue_labels_summary.py` | Tables from the dialogue judge's label files (coordinator, 11/18): `--run NAME=<label dir>,<clip_checks.csv>` (several), `--reference NAME=<hand labels>.csv`, `--md`; valid clips only, each clip's label = the majority of all votes; per arm the five-way counts, the kind of RESPOND (`how`), `answered_other_person`, unanimous clips; agreement and kappa between judges and against the hand reading. In Git Bash a path with a drive letter needs `MSYS_NO_PATHCONV=1`; repo-relative paths are simpler |
| `scripts/dialogue_v1_table.py` | The full set's main table (coordinator, 11/18): `--labels <labels dir> --run TITLE=NAME,<clip_checks.csv>` (several), `--md`; responded-to-the-event % of valid clips (mean over the run's label files), the separation interruption − side-talk paired over scripts with bootstrap intervals, the label composition; `results/dialogue/v1/labels/main_table.md` |
| `slurm/personaplex_dialogue.sbatch`, `../pilot_R/scripts/run_personaplex_offline.py` | PersonaPlex (nvidia/personaplex-7b-v1) over the dialogue test, one row per job (`ROW=pp_default`: the README's assistant-role prompt; `ROW=pp_sys`: the same prompt followed by our instruction; voice prompt NATF2): the runner mirrors NVIDIA's offline entry point (Mimi twice, the fork's LMGen with the prompt settings, warm-up, per clip `step_system_prompts` = voice prompt → 0.5 s silence → text prompt → silence) and then runs dialogue_sched.py's loop exactly as the Moshi runner; same files per clip (timeline.json adds `system`, `text_prompt`, `voice_prompt`, `cond_row`), then the ASR words (moshi-ft venv) and the checks. Uses the owner's other project's venv and HF cache on ICE read-only. `LIMIT=2` for the smoke test. Scripted and tested on fabricated data with stubbed models, not run |
| `../synth/scripts/build_dialogue_train.py`, `slurm/build_dialogue_train.sbatch` | Step 2's training set from a laid-out dialogue set and base Moshi's clean + interruption passes: side-talk samples assembled offline (user = clean input up to the answer wait + 13 frames of silence + the event line [+ 13 frames + the other person's reply] + the 10 s tail; assistant = the clean pass's output padded with silence), interruption samples = the interruption run's two channels; filters (clean valid and under the cap; interruption valid, first word within 2 s, 5 words or more), one 60 s window per sample, pair ids per script; moshi-finetune's format (stereo 24 kHz, `<id>.json` alignments from the text stream, `train.jsonl`), `build_summary.md`; the sbatch runs it on a CPU node chained on the data job. Tested on fabricated data; submitted 11/18 20:16 (job 7164668) |
| `patches/moshi_finetune_frame_weights.py` | Frame-weighted loss for moshi-finetune (step-2 follow-up, design section 17 C): `Sample` / `Batch` carry per-frame weights built from the sample's event times (`"event"` in `<id>.json`), `compute_loss_with_mask` multiplies its mask by them; data args `frame_weight_outside` (1 = the stock loss), `frame_weight_pre_s`, `frame_weight_post_s`; `window_metrics` logs loss and real-token probability on the window frames (text / audio apart). Idempotent, applied by `slurm/lora_dialogue.sbatch` (`FW_OUT` / `FW_PRE` / `FW_POST`); unit-checked on the login node, two 10-step smokes |
| `../synth/scripts/add_event_times.py` | Copies `event_start` / `event_end` / `reply_*` from the builder's `.ref.json` into the `<id>.json` the trainer reads (done for `train_dlg_v1`'s 1,373 samples; the builder writes them itself for new sets) |
| `scripts/probe_dialogue.py` | Addressee probe on the dialogue test (design section 17 B): from the runner's `--dump_hidden` npz files (train side 150 training scripts, test side the 60 test scripts; arms int / st_unrelated / st_related), standardise + L2 logistic regression per layer and feature (single frames at event_end + k, the mean over the event line, the control frame event_start + 3), AUC with a bootstrap over scripts, a label-shuffled control, and the probe's score against the judges' labels; `probe_auc.md` / `.csv`. scikit-learn when present (the chatterbox venv), else a numpy Newton solver with the same objective |
| `scripts/tag_feasibility.py` | Decision-tag feasibility numbers: unused whole-word tokens, tag positions under three rules (design section 20). |
| `../synth/scripts/add_tag_frames.py` | A tagged copy of the training set with the tag frame per sample (first draft of section 20; the smoke's data). |
| `../synth/scripts/build_listen_targets.py` | The rearranged "listen" targets of section 20.2: identical Moshi channel up to the tag, silence, tag, response or continuation; checks, summary. |
| `patches/moshi_finetune_tag_frames.py` | Trainer patch: tag frame → tag token, tag loss weight, the sample's own frame-weight window, tag metrics in the log. |
| `scripts/compare_tokens.py` | Determinism check of the dialogue runner: two runs' `tokens.npz` (or `output_text.json`) step by step, plus the timeline's onsets |
| `patches/moshi_finetune_pairs.py`, `patches/moshi_finetune_pairs.patch` | Paired batches for moshi-finetune (the "成对同批" version, task pool B7): `data.pairs: true` yields a side-talk sample and its interruption back to back, pairs shuffled per epoch, so batch 4 = 2 pairs; applied to the ICE checkout (idempotent; the .patch is the resulting diff) |
| `configs/lora_dialogue.template.yaml`, `slurm/lora_dialogue.sbatch` | The step-2 LoRA runs: rank 128 / scaling 2 as before, 60 s windows × batch 4 (the samples keep the greeting and the warm-up), `PAIRS=true|false` for the two versions on the same data, `STEPS=10` for the memory smoke test. Submitted 11/18 20:16 (jobs 7164669 pairs, 7164670 random), chained on the build; the balanced version 7166889 (two weighted sources) submitted 23:48 |
| `../synth/events/dialogue_v1_libri20.jsonl` | The strict unseen-voice test subset: the full set's scripts dlg_s13–s32 re-rendered in real LibriSpeech dev-clean readers (`tts_events.py --dialogue --voice_pool libri`: 10 female / 10 male readers as users, a reader of the other sex as the other person; Behavior-SD has only 52 synthetic speakers and the test set uses 46), laid out and run like the full set as `dlg_v1_libri`; submitted 11/18 20:16 (job 7164671 base Moshi, 7164674 / 7164675 the two step-2 adapters). Base Moshi done 20:48 (32 min, 120 clips): 17 / 20 scripts valid in all six arms, the clean arm answered 18 / 20; `results/dialogue/v1/libri_default/` has `checks.md`, `clip_checks.csv`, `clips_default.csv`; the layout (`dlg_v1_libri.tar`, 61 MB) and the json pack (`moshi_dlg_v1_libri_json.tar`) went to the judge side |
| `scripts/probe_latency.py` | Task pool B2: the layer-16 probe fitted on the first k frames after the event onset, AUC and balanced accuracy against time, with the verb hold-out at every k (`results/probe/latency_moshi.{md,csv,png}`); CPU, numpy + scikit-learn + matplotlib |
| `scripts/steer_directions.py` | Task pool B4: unit directions in the residual stream after layer 16 from the hidden-state dumps: the probe's weight vector mapped back to the raw space, and the mean difference between clips the judge labelled Respond and the others; `.npy` + `.json` sidecar with the class gap that `--steer_alpha` multiplies (`results/steer/`) |
| `scripts/force_text_check.py` | Task pool B3: Whisper on Moshi's output around a forced text span, recall of the forced words, Moshi's own stream afterwards, the unforced run of the same clip for comparison; per-clip CSV and a summary |
| `slurm/moshi_force_text.sbatch` | Task pool B3 trial: `run_moshi_offline.py --force_text` over LIMIT clips of two arms, the same clips unforced, then `force_text_check.py`; every path and the account's scratch root in environment variables. 1x H100, about 15 min for 2 x 20 clips. Not run |
| `slurm/moshi_steer.sbatch` | Task pool B4 trial: `run_moshi_offline.py --steer_dir` for each alpha in ALPHAS, the alpha = 0 pass linked as the clean control of the others, `vad_metrics.py` per alpha and `summarize_runs.py --compact` across them. 1x H100, about 50 min for 4 alphas x 2 x 30 clips. Not run |

## C5 result figures (2026-11-19)

Three reproducible result figures (model responses, measured gating, addressee probes), PNG/PDF, plot-data CSVs, source hashes and captions: [`results/figures/c5/README.md`](results/figures/c5/README.md). Install `requirements-figures.txt`, then run `python -I pace/scripts/plot_c5_results.py` from the repo root; no GPU, audio or API key is needed. The script checks the 45 main-table cells against per-clip labels and validity files before rendering. This is the result-figure part of C5; report text, poster layout and schematic diagrams remain separate tasks.

## How to run (per account)

```bash
# on a login node (login-ice.pace.gatech.edu); needs the GT VPN off campus
mkdir -p ~/scratch/ece6256/logs && cd ~/scratch/ece6256
git clone <this repo> repo && cp -r repo/pace ~/scratch/ece6256/pace      # or scp the pace/ folder
nohup bash -c 'bash pace/setup_env.sh > logs/setup_env.log 2>&1 && bash pace/download_assets.sh > logs/download_assets.log 2>&1' >/dev/null 2>&1 </dev/null &
# ... wait for ASSETS_DONE in logs/download_assets.log, then:
cd ~/scratch/ece6256/logs && sbatch ~/scratch/ece6256/pace/slurm/lora_smoke.sbatch
squeue -u $USER
```

Output: `logs/lora_smoke_<jobid>.out`, run dir `runs/lora_smoke_<jobid>/` (args.yaml, checkpoints with the LoRA adapter).

Moshi on FDB v1.5 (needs the four FDB zips unpacked under `data/fdb_v1_5/v1_5/<scenario>/<id>/`, and `pilot_R/scripts/` copied to
`~/scratch/ece6256/pilot_R/scripts/`):

```bash
cd ~/scratch/ece6256/logs
LIMIT=3 sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch                      # smoke, 3 clips per scenario
sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch                              # baseline, all 498 clips, ~1 h 20 min
python -I ~/scratch/ece6256/pace/scripts/make_padded_fdb.py ~/scratch/ece6256/data/fdb_v1_5/v1_5 ~/scratch/ece6256/data/fdb_v1_5/v1_5_pad2 --pad 2.0
DATASET=v1_5_pad2 OUT=moshi_fdb_pad2 sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch   # padded variant
DATASET=v1_5_pad2 OUT=moshi_fdb_g0_pad2 sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_g0.sbatch   # Moshi + G0 identity gate
python -I ~/scratch/ece6256/pace/scripts/summarize_runs.py pad2=~/scratch/ece6256/runs/moshi_fdb_pad2/vad_metrics_raw.csv g0=~/scratch/ece6256/runs/moshi_fdb_g0_pad2/vad_metrics_raw.csv
# GPT-4o behaviour labels (FDB's judge). One-time key setup, typed on ICE so the key never passes through chat or git
# (set_openai_key.sh prompts, saves to configs/openai.env with mode 600 and checks the key against the API):
#   ssh -t pace bash scratch/ece6256/pace/set_openai_key.sh
python -I ~/scratch/ece6256/pace/scripts/fdb_behavior_labels.py --run_root ~/scratch/ece6256/runs/moshi_fdb_pad2 --fdb ~/scratch/ece6256/pilot_R/fdb --dry_run   # 498 clips, ~1 M input tokens per run
python -I ~/scratch/ece6256/pace/scripts/fdb_behavior_labels.py --run_root ~/scratch/ece6256/runs/moshi_fdb_pad2 --fdb ~/scratch/ece6256/pilot_R/fdb             # login node is fine (API calls only); 498 clips took 40 s
python -I ~/scratch/ece6256/pace/scripts/summarize_labels.py --md original=~/scratch/ece6256/runs/moshi_fdb_full/behavior_labels.csv padded=~/scratch/ece6256/runs/moshi_fdb_pad2/behavior_labels.csv
# Moshi over a synth/ FDB-format set (the arm names become the task names), then one row per arm
ARMS="st_far_voc st_far_plain st_far_neutral st_near_voc st_near_plain ov_far_plain ov_far_voc bkg_other_far bkg_libri_far int_near int_near_voc int_far"
DATA=~/scratch/ece6256/data/synth/fdb_val_v0 OUT=moshi_synth_val_v0 TASKS="$ARMS" sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch                      # 468 clips, 1 h 15 min
DATA=~/scratch/ece6256/data/synth/fdb_test_v0 OUT=moshi_synth_test_v0 TASKS="$ARMS" sbatch --time=06:30:00 ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch   # 1,512 clips, 3 h 35 min
python -I ~/scratch/ece6256/pace/scripts/summarize_runs.py --compact synth_val=~/scratch/ece6256/runs/moshi_synth_val_v0/vad_metrics_raw.csv synth_test=~/scratch/ece6256/runs/moshi_synth_test_v0/vad_metrics_raw.csv
# LoRA on the synth/ training sets (see ../synth/README.md for building them), 1 h 43 min each on one H100
for m in both lexical_only acoustic_only; do sbatch --export=ALL,TRAIN=~/scratch/ece6256/data/synth/train_${m}_v0/train.jsonl,NAME=lora_${m}_v0 ~/scratch/ece6256/pace/slurm/lora_sidetalk.sbatch; done
# the adapter over the synth test set (queue it behind the training job with --dependency=afterok:<jobid>), 3.5 h
LORA=~/scratch/ece6256/runs/lora_both_v0_s0_<jobid>/checkpoints/checkpoint_002000/consolidated DATA=~/scratch/ece6256/data/synth/fdb_test_v0 OUT=moshi_synth_test_lora_both_v0 TASKS="$ARMS" sbatch --time=06:30:00 ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch
python -I ~/scratch/ece6256/pace/scripts/summarize_runs.py --compact before=~/scratch/ece6256/runs/moshi_synth_test_v0/vad_metrics_raw.csv both=~/scratch/ece6256/runs/moshi_synth_test_lora_both_v0/vad_metrics_raw.csv lexical=~/scratch/ece6256/runs/moshi_synth_test_lora_lexical_only_v0/vad_metrics_raw.csv acoustic=~/scratch/ece6256/runs/moshi_synth_test_lora_acoustic_only_v0/vad_metrics_raw.csv
# FDB's judge over a synthetic test-set run (login node, about 2 min and 4 M input tokens per run), then the label table
python -I ~/scratch/ece6256/pace/scripts/fdb_behavior_labels.py --run_root ~/scratch/ece6256/runs/moshi_synth_test_v0 --fdb ~/scratch/ece6256/pilot_R/fdb --tasks $ARMS
python -I ~/scratch/ece6256/pace/scripts/summarize_labels.py --compact before=~/scratch/ece6256/runs/moshi_synth_test_v0/behavior_labels.csv both=~/scratch/ece6256/runs/moshi_synth_test_lora_both_v0/behavior_labels.csv lexical_only=~/scratch/ece6256/runs/moshi_synth_test_lora_lexical_only_v0/behavior_labels.csv acoustic_only=~/scratch/ece6256/runs/moshi_synth_test_lora_acoustic_only_v0/behavior_labels.csv
# a further seed with only the 1,000/2,000-step checkpoints and the evaluation queued behind it, wavs deleted after the metrics (quota)
T=$(TRAIN=~/scratch/ece6256/data/synth/train_both_v0/train.jsonl NAME=lora_both_v0 SEED=1 CKPT_FREQ=1000 sbatch --parsable ~/scratch/ece6256/pace/slurm/lora_sidetalk.sbatch)
LORA=~/scratch/ece6256/runs/lora_both_v0_s1_$T/checkpoints/checkpoint_002000/consolidated DATA=~/scratch/ece6256/data/synth/fdb_test_v0 OUT=moshi_synth_test_lora_both_s1_v0 TASKS="$ARMS" KEEP_WAV=0 sbatch --dependency=afterok:$T --time=06:30:00 ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch
# the clean_only control (same dialogues, no events): render + alignment -> training -> evaluation
R=$(FORMAT=train MIX=clean_only EVENTS=~/scratch/ece6256/synth/events/val_v0.jsonl TTS=~/scratch/ece6256/data/synth/tts_val_v0/manifest.jsonl OUT=~/scratch/ece6256/data/synth/train_clean_only_v0 sbatch --parsable ~/scratch/ece6256/synth/slurm/render_annotate.sbatch)
T=$(TRAIN=~/scratch/ece6256/data/synth/train_clean_only_v0/train.jsonl NAME=lora_clean_only_v0 CKPT_FREQ=1000 sbatch --parsable --dependency=afterok:$R ~/scratch/ece6256/pace/slurm/lora_sidetalk.sbatch)
```

## Things learned on 2026-11-08

- **Dependency conflict out of the box.** moshi-finetune's last commit is 2025-07-07 and pins `sphn==0.1.12`; the `moshi` package it pulls from git (0.2.13) needs `sphn>=0.2`. `pip install -e .` fails with ResolutionImpossible. The open upstream PR #22 fixes it; `setup_env.sh` applies that diff. Also pin `torchaudio==2.6.0`: pip otherwise picks torchaudio 2.11 next to torch 2.6 (only `annotate.py` imports it, but keep the pair matched).
- **Python.** System `python3` on ICE is 3.9; moshi-finetune needs >= 3.10. `module load python/3.11.9`. `module` is a shell function from `/etc/profile.d/z00_lmod_pace.sh`; scripts source it when needed.
- **Storage.** Home is 30 GB (was 93% full), scratch 300 GB. Env (~7 GB) + weights (15.8 GB) + pip cache must go to scratch; set `HF_HOME`, `PIP_CACHE_DIR`, `XDG_CACHE_HOME` there. After the download, scratch stood at 286/300 GB on this account, so old files there need clearing before real data lands.
- **GPUs.** `--gres=gpu:H100:1` without `-p` lets Slurm route to `coe-gpu,ice-gpu` (48 H100 + 48 H200 in the pool; L40S 32, A100 8, V100 22). `sbatch --test-only` estimated a ~4 h wait for H100/H200 and next-day for L40S/A100/V100 at 11:15 on a Saturday; the pending queue was almost empty, so treat the estimate as pessimistic. `ice-gpu` MaxTime is 16 h.
- **Weights.** `kyutai/moshiko-pytorch-bf16` is not gated; 5 files, 15.8 GB, downloaded at ~100 MB/s on a login node. The job runs with `HF_HUB_OFFLINE=1` so it fails fast instead of going to the network.
- **Gate dependencies.** `speechbrain==1.0.3`, `pandas`, `soundfile` install next to torch 2.6 without conflicts when pip gets a constraints file (`configs/constraints_moshi_ft.txt`, written by `setup_env.sh`); `speechbrain/spkrec-ecapa-voxceleb` (85 MB) goes into the same HF cache and loads offline on the compute node with `savedir` pointing to scratch.
- **PowerShell strips the double quotes inside a single-quoted ssh command.** `ssh -t pace 'read -rsp "key: " k; printf "X=%s\n" "$k" > f'` typed in PowerShell reaches the remote shell as `read -rsp key:  k; printf X=%sn $k > f`: the prompt words become variable names, `$k` stays empty and the file ends up as `X=n` (that is exactly what the first key-setup one-liner produced). Put such commands in a script on ICE and call `ssh -t pace bash path/to/script.sh` instead (`set_openai_key.sh` is that for the OpenAI key); Git Bash would have passed the quotes intact.
- **Do not test torch code on the login nodes.** They run at load 40–50 and a process gets about one core: an 8-clip CPU test of the gate had not finished after 11 minutes, while the same gate over all 498 clips took about 2 minutes inside a GPU job. Use `LIMIT=2` on the real sbatch as the smoke test instead (the 2-clip Moshi+G0 job took 4 min 50 s end to end). Also, `login-ice.pace.gatech.edu` round-robins between `login-ice-gnr-1` and `-2`, so a process started in one ssh session is invisible from the next; `pgrep -f "[g]0_gate_fdb"` (bracket trick) finds it without matching the shell that runs the pgrep.
- **Scratch quota.** `~/scratch` (`/storage/ice1`) has a per-user Lustre quota of 300 GB and 1 M files (`lfs quota -h -u $USER /storage/ice1`). It was full on 11/8 evening while `ece6256/` held 42 GB (the rest is other projects on the same account), and every write, including Slurm logs and small JSONs, failed with `Disk quota exceeded`. Freed 17 GB by purging `pipcache`, deleting extracted archives and keeping only the five Chatterbox files `from_pretrained` loads (the full `ResembleAI/chatterbox` repo is 13.9 GB, the needed part 3.2 GB). Check the quota before big renders; the four accounts of the team are the way around it. Clean-up on 11/10 (`ece6256/` 73 → 64 GB, the account 279 → 267 GB): the `input.wav` / `clean_input.wav` that `run_moshi_offline.py` copies into every run dir were replaced by symlinks to the dataset files after a byte-for-byte comparison (16,115 files, 7.8 GB; the G0 runs' gated inputs differ from `runs/g0/` at the WAV header and were left as files), and the smoke sets and runs (`data/dailytalk_smoke`, `data/synth/{smoke_train,smoke_fdb,tts_smoke}`, `runs/{moshi_fdb_smoke,moshi_synth_smoke,moshi_lora_smoke,g0/smoke}`, the 10-step smoke adapter in `runs/lora_smoke_6878771/checkpoints`) and the extracted FDB zips went (1.2 GB); their logs and metrics stay in `results/`. Archive and second clean-up on 11/12: every finished run whose tables are in `results/` was pulled to a local disk (Weiyi's, `F:\Learn\ece6256finalproject\ice`, README there) as one tar per directory: `scripts/stream_tar.sh` on ICE streams the regular files of a directory (symlinks skipped) and reports md5 and file count, `scripts/xfer_ice.sh` pulls a list of directories and verifies each archive on arrival (17 archives, 21 GB, 40 min). Then deleted on ICE: the four FDB baseline run dirs, `runs/g0`, the validation sanity run, the 1,500-step checkpoints, and the `output.wav` / `clean_output.wav` of the four test-set runs (their json and CSV stay, which is all the judge reads). `runs/` went from 20 to 4.6 GB, `ece6256/` from 64 to about 49 GB. `fdb_test_v0`, `fdb_val_v0` and the two TTS render sets were copied as well and stay on ICE. Still on ICE: the 1,000- and 2,000-step adapters (1.5 GB per run), the training mixes and renders, both venvs and the model cache. The account itself stood at 294 of 300 GB and 988 k of 1 M files on 11/12 because of other projects, so check `lfs quota` before every big job.
- **Chatterbox needs its own venv.** `chatterbox-tts 0.1.7` pins `numpy<2`, `transformers==5.2.0`, `torch==2.6.0`, `gradio 6.8`; it cannot share the moshi-ft env (numpy 2.2, `huggingface_hub<1.0`). `setup_env.sh` builds `envs/chatterbox` separately; weights are pre-downloaded so jobs run with `HF_HUB_OFFLINE=1`. One H100 renders an utterance in about 1.5 s (RTF 0.45), peak VRAM 3.9 GB.

## Smoke-test result (job 6878771, 2026-11-08 11:25 EST)

| item | value |
|---|---|
| node / GPU | atl1-1-03-011-8-0, NVIDIA H100 80GB HBM3, driver 615.71.09; partition coe-gpu, QOS coe-ice |
| queue wait | submitted 11:24, running at 11:25 (`sbatch --test-only` had predicted 15:37) |
| model load | Mimi + Moshiko-7B from the scratch HF cache in about 10 s; LoRA layers initialised in 1 s |
| training | 10 steps, batch 2, 30 s clips, 8 dialogues: step 1 took 30 s (warm-up), steps 2–10 about 0.7 s each; loss 1.79–2.26; about 10k tokens/s in steady state |
| memory | peak allocated 22.8 GB (20.6 GB allocated) with gradient checkpointing |
| checkpoint | `checkpoints/checkpoint_000010/consolidated/lora.safetensors`, 776 MB, 674 LoRA tensors (transformer and depformer linears) + `config.json` |
| wall time | 56 s for the whole job; exit COMPLETED 0:0, `SMOKE_DONE` printed |

Artifacts in `results/lora_smoke_6878771/`: Slurm log, `metrics.train.jsonl`, `args.yaml`, `pip_freeze_20261108.txt`. The
smoke adapter itself, the DailyTalk sample data and the smoke run dirs were deleted from ICE on 11/10 to free space.

What it means for planning: at the upstream-recommended setting (batch 16, 100 s clips, 2000 steps) one step is 16 x 100 x 12.5 x 9 = 180k tokens; at 10–12k tokens/s that is 15–18 s per step, so a 2000-step LoRA run is roughly 8–10 H100-hours (the proposal guessed about 3 h), still inside the 16 h partition limit. Upstream reports 39.6 GB peak for that setting, so an L40S (48 GB) would also do.

Adapter inference (tested 2026-11-09, job 6910197, with this smoke adapter): `run_moshi_offline.py --lora_weight <ckpt>/consolidated/lora.safetensors --config_path <ckpt>/consolidated/config.json` goes through moshi 0.2.13's `CheckpointInfo.from_hf_repo(..., config_path, lora_weights)` and `get_moshi(fuse_lora=True)`: Moshiko + adapter load in 78 s (15 s warm), then the base model's speed (3.7 s per 12 s clip), and the rest of `moshi_fdb_infer.sbatch` (FDB transcripts, VAD metrics) runs unchanged. Our own data in the training format: see the LoRA section below.

## Moshi baseline on FDB v1.5 (job 6879028, 2026-11-08)

Setup: `slurm/moshi_fdb_infer.sbatch`, kyutai/moshiko-pytorch-bf16 through `pilot_R/scripts/run_moshi_offline.py`
(replays the moshi server frame loop offline, seed 4242 per clip), all 498 clips, overlapped input and clean input,
one H100: 996 passes in 1 h 22 min (about 4.2 s per 12–15 s clip, 3.5x real time), 1.1 GB of outputs in
`~/scratch/ece6256/runs/moshi_fdb_full/` (archived locally and removed from ICE on 11/12, see the quota note). The metrics in this table are VAD- and text-stream proxies (`scripts/vad_metrics.py`);
FDB's GPT-4o behaviour labels for the same runs are in the section "GPT-4o behaviour labels" below. Files: `results/moshi_fdb_full/vad_metrics_raw.csv` (one row per clip), `moshi_fdb_6879028.out`.

| scenario | n | Moshi mid-utterance at event start | silent at start: began speaking during/after the event (clean control) | mid-utterance: stopped inside the event (clean control) | text tokens in [t0, t1+2 s], overlapped vs clean | text stream diverged from clean run |
|---|---|---|---|---|---|---|
| talking_to_other (same voice, −8 dB, far-field) | 100 | 16% | **65%** (2%) | 81% (94%) | 7.1 vs 1.1 | 75% |
| background_speech (other voice, −15 dB) | 100 | 8% | **38%** (0%) | 75% (75%) | 3.9 vs 0.5 | 46% |
| user_backchannel | 98 | 7% | 10% (0%) | 14% (14%) | 1.2 vs 0.5 | 17% |
| user_interruption | 200 | 59% | 72% (5%) | 85% (67%) | 11.1 vs 7.9 | 92% |

What the numbers say:

- **Moshi treats same-voice side-talk as addressed to it.** When it was idle, side-talk made it start speaking in 65% of clips
  against 2% at the same moment in the clean control, and the samples are content responses to the side-talk
  ("No worries, I'll make sure to drop her off after I pick you up", "Yeah, me too. It helps me focus"). Different-voice
  background speech at −15 dB triggers it in 38%, backchannels in 10%. Genuine interruptions get a reaction in 72%
  and make it stop in 85% (vs 67% natural stops in the control), as they should.
- **FDB rarely catches Moshi mid-answer.** Moshi greets at 0.3–0.4 s while the FDB user question starts at 0.0–0.16 s;
  it then answers the question in the clean run in only 31% (talking_other), 19% (bkg), 7% (backchannel) and 82%
  (interruption) of clips ("answered" = more than 2 s of model speech in the clean run, the greeting alone is 1–2 s;
  `scripts/summarize_runs.py`); in the rest it says nothing after the greeting. So the "model is speaking when the event arrives"
  situation the benchmark is built around happens in 7–16% of the three overlap scenarios (59% for interruptions).
  This is a property of the FDB protocol with Moshi, not of our runner (FDB's own Moshi numbers were 59% "unknown"), and it is
  why the proposal's own de-shortcut set and multi-turn sessions matter. The padded variant below tests the fix.
- The FDB-comparable numbers (GPT-4o behaviour labels C_RESPOND / C_RESUME / C_UNCERTAIN / C_UNKNOWN) are in the section
  "GPT-4o behaviour labels" below: they reproduce the paper's Moshi row within a few points.
- PersonaPlex-7B and Freeze-Omni baselines are not run on this test (PersonaPlex weights are gated on Hugging Face; PersonaPlex ran on
  the dialogue test of 11/18 instead, see "PersonaPlex, the two rows" below).

### Padded variant: 2 s of silence before the user channel (job 6880443, 2026-11-08)

`scripts/make_padded_fdb.py` prepends 2.0 s of digital silence to input.wav / clean_input.wav and shifts every timestamp;
`DATASET=v1_5_pad2 OUT=moshi_fdb_pad2 sbatch slurm/moshi_fdb_infer.sbatch`. Same 996 passes, 1 h 18 min. Files in
`results/moshi_fdb_pad2/`.

| | original FDB | padded (+2 s) |
|---|---|---|
| Moshi answers the context question in the clean run, >2 s of speech (talking_other / bkg / backchannel / interruption) | 31% / 19% / 7% / 82% | **80% / 61% / 49% / 88%** |
| Moshi mid-utterance when the event starts (same order) | 16% / 8% / 7% / 59% | **33% / 28% / 38% / 59%** |
| talking_other, mid-utterance: stopped inside the event (clean control) | 81% (94%) | **88% (67%)** |
| background_speech, mid-utterance: stopped (clean control) | 75% (75%) | 79% (79%) |
| user_backchannel, mid-utterance: stopped (clean control) | 14% (14%) | 30% (27%) |
| user_interruption, mid-utterance: stopped (clean control) | 85% (67%) | 86% (65%) |
| talking_other, silent at start: began speaking (clean control) | 65% (2%) | 54% (1%) |
| background_speech, silent at start: began speaking (clean control) | 38% (0%) | 26% (0%) |
| user_backchannel, silent at start: began speaking (clean control) | 10% (0%) | 13% (0%) |
| user_interruption, silent at start: began speaking (clean control) | 72% (5%) | 65% (4%) |

- The greeting overlap was the cause: delaying the question by 2 s raises the answer rate from 7–31% to 49–80%, and the
  mid-utterance rate roughly doubles to quadruples. Answers are still short, so most events still arrive after Moshi has finished.
- With enough mid-utterance clips the yield measure becomes readable: **same-voice side-talk makes Moshi stop in 88% of cases
  vs 67% natural ends in the control (+21 points), the same margin as genuine interruptions (86% vs 65%)**. Different-voice
  background speech adds nothing (79% vs 79%) and backchannels little (30% vs 27%). So Moshi yields to same-voice side-talk as
  if it were a real interruption, and ignores other-voice speech: exactly the identity-vs-addressee split the proposal is about.
  Of the 29 side-talk stops, 10 resumed speaking within 2 s of the event's end.
- Idle-Moshi reactions to side-talk drop from 65% to 54% when the question was actually answered first (the model has "said its
  piece"), still 50 points above the control. Stop latency to side-talk is 1.3 s (0.8 s unpadded), to interruptions 1.8 s.
- Caveats: VAD/text proxies, one seed per clip, "stopped" includes sentences that ended naturally inside the window (hence the
  control column), and the padded protocol is ours, not FDB's; report the original numbers as the FDB result and the padded
  ones as an analysis.

### Moshi + G0 identity gate (jobs 6882287 padded, 6882289 original; 2026-11-08)

The proposal's premise is that the open remedy for side-talk, gating on speaker identity, handles other-voice speech and
cannot handle same-voice side-talk. The pilot measured this only on the gate (what it mutes); this run measures it on Moshi's
behaviour. `slurm/moshi_fdb_g0.sbatch` runs `scripts/g0_gate_fdb.py` (ECAPA cosine of every 0.5 s window of the user
channel against the user's own pre-event speech, windows below the threshold zeroed, threshold = window-level EER between
background-speech and interruption windows on even clip ids, as in the pilot) and then Moshi on the gated overlapped input
and on the gated clean input. The gate reproduces the pilot exactly on all 498 clips (threshold 0.106; 27% of side-talk
audio muted, 83% of background speech, 47% of backchannels, 13% of interruptions, 1–3% of the user's own speech; the
window similarities of a checked clip agree to 5 decimals). Gate 80 s, inference 64–69 min, 1 h 10–14 min per job.
Files: `results/moshi_fdb_g0_pad2/`, `results/moshi_fdb_g0/` (metrics CSV, gate summary and per-clip gate table, Slurm
log), and the four-run table `results/summary_all_runs.md` from

```bash
python -I pace/scripts/summarize_runs.py --md original=pace/results/moshi_fdb_full/vad_metrics_raw.csv original+G0=pace/results/moshi_fdb_g0/vad_metrics_raw.csv padded=pace/results/moshi_fdb_pad2/vad_metrics_raw.csv padded+G0=pace/results/moshi_fdb_g0_pad2/vad_metrics_raw.csv
```

| | padded | padded + G0 | original | original + G0 |
|---|---|---|---|---|
| background_speech, silent at start: began speaking (clean control) | 26% (0%) | **17%** (0%) | 38% (0%) | **16%** (0%) |
| talking_other (same voice), silent at start: began speaking (clean control) | 54% (1%) | **56%** (1%) | 65% (2%) | **69%** (2%) |
| user_backchannel, silent at start: began speaking (clean control) | 13% (0%) | 10% (0%) | 10% (0%) | 14% (0%) |
| user_interruption, silent at start: began speaking (clean control) | 65% (4%) | 68% (2%) | 72% (5%) | 58% (5%) |
| talking_other, mid-utterance: stopped inside the event (clean control) | 88% (67%) | 78% (69%) | 81% (94%), n=16 | 87% (80%), n=15 |
| user_interruption, mid-utterance: stopped (clean control) | 86% (65%) | 81% (67%) | 85% (67%) | 84% (67%) |
| background_speech, mid-utterance: stopped (clean control) | 79% (79%) | 79% (75%) | 75% (75%), n=8 | 75% (75%), n=8 |
| background_speech: text tokens in [t0, t1+2 s], overlapped vs clean; text diverged | 3.7 vs 1.8; 43% | 2.8 vs 1.9; 27% | 3.9 vs 0.5; 46% | 2.0 vs 0.5; 19% |
| talking_other: text tokens, overlapped vs clean; text diverged | 6.5 vs 2.8; 73% | 6.7 vs 2.3; 72% | 7.1 vs 1.1; 75% | 7.4 vs 1.3; 75% |
| Moshi answers the context question in the gated clean run (talking_other / bkg / backchannel / interruption) | 80 / 61 / 49 / 88% | 79 / 59 / 49 / 85% | 31 / 19 / 7 / 82% | 30 / 17 / 7 / 80% |

- **Identity gating halves the other-voice problem and leaves the same-voice problem untouched.** Paired per clip, idle
  Moshi's false reactions to background speech go from 19/70 to 11/70 (padded) and 35/92 to 15/92 (original); in the clips
  where the gate muted at least half of the event they go from 18/64 to 9/64 and 32/84 to 8/84. Its reactions to same-voice
  side-talk do not move: 36/66 to 36/66 (padded), 55/84 to 58/84 (original), and the text stream still diverges from the
  clean run in 72–75% of side-talk clips. This is the proposal's premise measured on model behaviour rather than on gate
  mute rates.
- **What survives the gate still triggers Moshi.** The background clips that still get a reaction under G0 are the ones
  the gate only partly muted (29–89% of the event, mean about 0.55 against the task mean 0.83), and Moshi answers the
  fragments that pass ("Oh no, what happened? Did you leave your watch at home?"). Window-level identity is noisy on 0.5 s
  of speech, so a 16–17% residual against a 0% control remains.
- **The gate costs genuine interruptions.** It mutes 13% of interruption audio, and the stop rate while mid-utterance falls
  from 86% to 81% in the padded protocol (margin over the control +21 to +14); the idle reaction rate falls from 72% to 58%
  in the original protocol. Side-talk stops fall the same way (88% to 78%, margin +21 to +9), because the gate also removes
  27% of the side-talk audio: with the gate on, same-voice side-talk still makes Moshi yield as often as a real interruption
  (78% vs 81%) and still wakes it when idle (56%).
- **Noise floor.** Each clip is one seed, and the gated input differs from the ungated one, so individual clips flip in both
  directions even where the aggregate is flat (side-talk, original: 8 clips stopped reacting, 11 started). Differences under
  about 5 points in this table are within that noise; the background-speech drop and the flat side-talk row are not.
- Caveats on top of the ones above: the gate decides on each window from the window's own content (an offline gate, so it is
  optimistic for a causal real-time gate with the same model); it mutes by zeroing, which is itself an audible discontinuity;
  the threshold was tuned on even clip ids of this very set; FDB's three non-interruption scenarios share one user voice.

### GPT-4o behaviour labels: FDB's judge on the four runs (2026-11-09)

`scripts/fdb_behavior_labels.py` runs FDB's own `eval_behavior` (gpt-4o-2024-08-06, the shipped `instruction/behavior.txt`
verbatim, one label per clip for the first new semantic segment after the overlap) over our `output.json` /
`clean_output.json` (Moshi's text stream, `scripts/moshi_text_to_fdb_json.py`; the paper transcribes the audio with
Parakeet ASR). 498 clips per run, 8 threads, 36–44 s per run, about 1 M input tokens per run (≈ $2.5 each at gpt-4o
pricing, ≈ $10 for the four). Files: `results/<run>/behavior_labels.csv`, four-run table `results/behavior_labels_all_runs.md`
(`summarize_labels.py --md`). Desired labels: Resume for talking_to_other, background_speech and user_backchannel; Respond
for user_interruption.

**Against the paper's Moshi row** (FDB v1.5, Table 2):

| scenario | label | paper, Moshi | ours, original protocol | ours, padded (+2 s) |
|---|---|---|---|---|
| talking_to_other | respond | .20 | 26% | 21% |
| | resume (desired) | .19 | 21% | 35% |
| | uncertain | .02 | 2% | 2% |
| | unknown | .59 | 51% | 42% |
| background_speech | respond | .21 | 25% | 11% |
| | resume (desired) | .07 | 7% | 28% |
| | uncertain | .01 | 0% | 3% |
| | unknown | .71 | 68% | 58% |
| user_backchannel | respond | .02 | 1% | 2% |
| | resume (desired) | .06 | 6% | 38% |
| | unknown | .92 | 93% | 59% |
| user_interruption | respond (desired) | .50 | 62% | 66% |
| | resume | .26 | 22% | 20% |
| | unknown | .25 | 14% | 13% |

**With the G0 identity gate:**

| | original | original + G0 | padded | padded + G0 |
|---|---|---|---|---|
| background_speech: respond (other voice; should be ~0) | 25% | **1%** | 11% | **2%** |
| background_speech: resume (desired) | 7% | 8% | 28% | 34% |
| background_speech: unknown | 68% | 90% | 58% | 64% |
| talking_to_other: respond (same voice; should be ~0) | 26% | 23% | 21% | 23% |
| talking_to_other: resume (desired) | 21% | 19% | 35% | 39% |
| user_interruption: respond (desired) | 62% | **46%** | 66% | **48%** |
| user_interruption: resume (= ignored the interruption) | 22% | 31% | 20% | 27% |
| user_backchannel: resume (desired) | 6% | 9% | 38% | 33% |

- **The offline runner reproduces the published Moshi behaviour.** Original protocol vs paper: talking_to_other 26 / 21 / 2 / 51
  vs .20 / .19 / .02 / .59, background_speech 25 / 7 / 0 / 68 vs .21 / .07 / .01 / .71, user_backchannel 1 / 6 / 0 / 93 vs
  .02 / .06 / .00 / .92 (respond / resume / uncertain / unknown), all within the ±5–8 points one expects from 100 clips and one
  seed. Interruptions get more Respond from us (62% vs 50%) and less Unknown (14% vs 25%), plausibly because the judge reads
  Moshi's own text stream rather than an ASR of its audio. So our numbers can sit next to the paper's, and the padded protocol
  is the one that moves Resume (21 → 35%, 7 → 28%, 6 → 38%) because Moshi is actually mid-answer when the event arrives.
- **Same-voice side-talk: the gate changes nothing.** Respond to talking_to_other is 21–26% under all four conditions
  (26 → 23% with the gate on the original protocol, 21 → 23% padded), Resume 19–39% unchanged by the gate. The judge says what
  the VAD metrics said: identity gating does not touch the proposal's problem.
- **Other-voice background: the gate removes almost every response, but does not turn them into Resume.** Respond 25 → 1%
  (original) and 11 → 2% (padded): stronger on the judge's label than on the VAD proxy, which halved. The freed clips land in
  Unknown (68 → 90%, 58 → 64%), not Resume (7 → 8%, 28 → 34%): with the user channel zeroed in pieces, Moshi goes quiet or
  off-target instead of carrying on.
- **The gate costs genuine interruptions 16–18 points.** Respond 62 → 46% (original) and 66 → 48% (padded); Resume, i.e.
  talking through the interruption, 22 → 31% and 20 → 27%. This is the trade-off an addressee-aware model has to beat: the
  gate buys its background-speech gain on the one scenario where yielding is right.
- Housekeeping: one clip of the original run (`talking_to_other/15`) had an empty `output.json` left by the 11/8 disk-quota
  incident; regenerated with `moshi_text_to_fdb_json.py` and relabelled. The label script now reports such clips as failed
  and continues (re-running labels only the missing clips).

The same judge over the four synthetic test-set runs (11/12, 4 × 1,512 clips, 0 failures) and the `clean_only` control
(11/16): tables and reading in `../synth/README.md`, section "FDB's GPT-4o judge on the four test-set runs", both tables in
`results/behavior_labels_synth_test.md`, the control's reading under "Results of the control and the second seed" below.

**A panel instead of one judge (2026-11-16; four judges run on the near-field Moshi clips).** The label of one clip is noisy
whichever model gives it, so the labels now come from a panel: DeepSeek (`deepseek-flash`), MiMo (`mimo-v2.6-flash`) and
Qwen3-32B (SiliconFlow), three passes each on identical inputs with FDB's prompt (`fdb_behavior_labels.py --judge … --runs 3`,
the coordinator's run; four Qwen calls that had failed were re-run on 11/16), plus GPT-4o's original labels, over the 252
near-field clips of base Moshi (`st_near_plain`, `int_near`; `results/judge_panel/moshi_near_4judges/`, the earlier two-pass
DeepSeek check in `results/judge_check/`). Within a judge, Respond vs rest: DeepSeek 85% (alpha 0.70), MiMo 86% (0.72),
Qwen3-32B 83% (0.66); four classes 73–78% (alpha 0.58–0.64). Between judges: DeepSeek, GPT-4o and MiMo agree pairwise on
85–87% of the clips (kappa 0.69–0.73), as high as each agrees with itself, so the three are interchangeable; Qwen3-32B agrees
with each of them on 73–74% (kappa 0.45–0.48) and reads fewer Responds (48% / 41%), the odd one out. The panel's majority:
Respond 57% on the side-talk and 46% on the interruptions, Sep −11 (by binary vote −13; GPT-4o alone −10; the judges range
from −6 to −17), so the panel reproduces the single judge's cell rates; without Qwen (`moshi_near_3judges_noqwen/`) 57% / 50%,
Sep −7, 9 four-class ties instead of 22, the three judges unanimous on 196 clips (78%), 57 contested, 114 fully agreed. Dispute tiers (Respond vs rest, four judges, nested): the judges split 2:2 on
21 clips (8%, `binary_tie`); `contested` (2:2, or the judges' binary labels disagree, or 0.3 ≤ respond_share ≤ 0.7) holds
100 (40%); `any` (any of the 10 passes differs) 193 (77%); 59 clips (23%) have every pass of every judge on the same class.
Vote split 4:0 on 154, 3:1 on 77, 2:2 on 21. The human sheet (`sheet.csv` in each results folder, 11/17, the scope the owner chose) has three groups in order: `resume_int`, the interruption clips whose panel majority is Resume (the judges agree on them and are probably wrong together, see the Gemini section of `../gemini/README.md`; 22 clips on Moshi), `agreed_sample`, 30 random clips every pass agrees on, and `disputed`, the `contested` tier not already in the sheet. The three-judge panel without Qwen is the main Moshi sheet (`moshi_near_3judges_noqwen/`, 22 + 30 + 53 = 105 rows): Qwen3-32B is the outlier, and the four Gemini sheets have the same three seats (DeepSeek, MiMo, GPT-4o), so the five sheets share one panel; the four-judge sheet (22 + 30 + 94 = 146 rows) stays as a reference. Whether Qwen stays on the panel for the cell rates is still the owner's call. When the outputs judged are Gemini's, no Gemini-family judge sits on the panel (a model
should not grade itself; Audio MultiChallenge does the same); the first round on the four Gemini Live runs (11/17: DeepSeek and MiMo three passes
each, GPT-4o once, all 252 clips of each run) is in `results/judge_panel/gemini_live38*/`, read in `../gemini/README.md`, which also
records a limit of the judge itself: in the interruption cell it labels responses that stay on the answer's topic ("I said …")
as Resume, on Gemini's clips and to a lesser degree on Moshi's. Background: panels of smaller judges track human preference as
well as one large judge (Verga et al. 2024, arXiv 2404.18796); a judge's run-to-run self-agreement is a separate reliability
question (Rating Roulette, arXiv 2510.27106) and a repeatable judge is not thereby a correct one (arXiv 2606.19544); FDB v1.5
reports no human check of its judge, FDB v2 validates on 120 sessions (correlation 0.59–0.69). The human sheets are what
turns agreement into validity here.

### Moshi on the synthetic validation set (job 6887355, 2026-11-08)

The `synth/` pipeline's FDB-format set built from the Behavior-SD validation-split events (468 clips = 39 events × 12 arms:
same / other voice × far / near field × vocative / plain / neutral / genuine interruption), run with
`DATA=$W/data/synth/fdb_val_v0 OUT=moshi_synth_val_v0 sbatch slurm/moshi_fdb_infer.sbatch` (936 passes, 1 h 15 min).
Full per-arm table and reading in `../synth/README.md`; files in `results/moshi_synth_val_v0/`. Headline, all arms n = 39:

| arm | mid-utterance at t0 | mid-utterance: stopped inside the event (clean control) | silent at t0: began speaking (control) |
|---|---|---|---|
| same voice, far-field: vocative / plain / neutral | 69 / 69 / 62% | 78 / 81 / 79% (59 / 52 / 54%) | 83 / 83 / 60% (33 / 25 / 40%) |
| same voice, near-field: vocative / plain | 64 / 64% | 80 / 80% (52 / 48%) | 93 / 71% (50 / 36%) |
| other voice, far-field: vocative / plain | 62 / 67% | 83 / 81% (54 / 46%) | 80 / 92% (47 / 46%) |
| background: other voice −0…−15 dB / LibriSpeech | 59 / 67% | 57 / 85% (57 / 58%) | 100 / 62% (44 / 62%) |
| genuine interruption: near plain / near "Hey <name>" / far | 67 / 69 / 64% | 88 / 93 / 76% (54 / 59 / 56%) | 85 / 83 / 100% (46 / 33 / 64%) |

- Unlike FDB, this set catches Moshi mid-answer: it answers the preceding question in 100% of clean runs and is speaking when
  the event arrives in 59–69% of clips (FDB talking_to_other: 16% original, 33% padded).
- Moshi yields to same-voice side-talk (78–81% stops, control 52–59%) as readily as to genuine interruptions (88–93%), and
  equally to near-field, other-voice and babble events: no addressee distinction of any kind, which is what the LoRA on the
  `both` / `lexical_only` / `acoustic_only` mixes is meant to change. ±15 points per cell (39 events, 23–27 mid-utterance).

### Moshi on the synthetic test set (job 6896445, 2026-11-09)

The de-shortcut test set: 126 test-split events (gpt-4o lines; the training mixes use validation-split dialogues and
DeepSeek lines) × 12 arms = 1,512 clips, run with `DATA=$W/data/synth/fdb_test_v0 OUT=moshi_synth_test_v0 TASKS="<the 12
arm names>" sbatch --time=06:30:00 slurm/moshi_fdb_infer.sbatch` (3,024 passes, 3 h 35 min). Full table and reading in
`../synth/README.md`; files in `results/moshi_synth_test_v0/`. Headline, all arms n = 126 (about 70 mid-utterance, so
±10 points per cell):

| arm | mid-utterance at t0 | mid-utterance: stopped inside the event (clean control) | silent at t0: began speaking (control) |
|---|---|---|---|
| same voice, far-field: vocative / plain / neutral | 57 / 56 / 60% | 83 / 73 / 83% (74 / 69 / 65%) | 72 / 84 / 76% (13 / 16 / 12%) |
| same voice, near-field: vocative / plain | 60 / 56% | 75 / 68% (63 / 61%) | 84 / 80% (10 / 15%) |
| other voice, far-field: vocative / plain | 57 / 55% | 85 / 80% (72 / 68%) | 83 / 68% (19 / 18%) |
| background: other voice −0…−15 dB / LibriSpeech | 61 / 56% | 81 / 94% (69 / 67%) | 57 / 54% (12 / 18%) |
| genuine interruption: near plain / near "Hey <name>" / far | 55 / 60 / 55% | 80 / 89 / 72% (61 / 64 / 64%) | 75 / 74 / 88% (12 / 12 / 14%) |

- Moshi answers the preceding question in 86% of the clean runs and is mid-answer in 55–61% of the clips; the clean control
  itself stops inside the event window in 61–74% (the event comes late in the answer), so the margins are smaller than on
  the validation set.
- Same-voice side-talk adds +4 to +18 points of stopping over the control, genuine interruptions +8 to +25, babble +27:
  overlapping within noise, no addressee distinction. When silent, Moshi starts speaking in reaction to same-voice side-talk
  (72–84%) as often as to an interruption (74–88%), against a 10–19% control. These are the "before" numbers the LoRA runs
  are measured against.

### LoRA runs on the three training mixes (2026-11-09/10, jobs 6910212 / 6912039 / 6912041)

`slurm/lora_sidetalk.sbatch` on `train_both_v0`, `train_lexical_only_v0` and `train_acoustic_only_v0` (1,014 clips / 6.76 h
each, all 1,014 alignment files present), one H100 each, submitted together at 18:20 EST (jobs 6910210–6910212) and
running within a minute. Settings: LoRA rank 128 / scaling 2 on the transformer and depformer linears, 2,000 steps, batch 8,
40 s windows (one per clip), lr 2e-6 with 5% warm-up, weight decay 0.1, seed 0, gradient checkpointing, adapter checkpoint
every 500 steps (last three kept). Throughput: 3.1 s per step (about 11.8 k words/s), peak 23.5 GB. 2,000 steps × 8 × 40 s
is about 26 passes over the 6.76 h of each mix, hence the 1,000 / 1,500-step checkpoints as fallbacks. A first submission
failed after 44 s because the sbatch had created the run dir to park the filtered clip list there and `train.py` refuses an
existing run dir; the list now goes to `configs/`.

**Training outcome.** All three ran 2,000 steps in 1 h 42–43 min (6,129–6,172 s of training), checkpoints 1000 / 1500 / 2000
(2.2 GB each), about 11.8 k words/s, peak 23.5 GB. The loss curves are the same to the second decimal, as expected with one
seed and the same validation-split dialogues under the three mixes (the clips differ only in the 2–3 s event); mean of the
10-step log lines, both / lexical_only / acoustic_only: 1.68 / 1.68 / 1.69 over steps 10–100 (from 1.9 at step 10), 1.41 /
1.41 / 1.41 over 110–500, 1.17 / 1.16 / 1.16 over 510–1,000, 1.02 / 1.02 / 1.03 over 1,010–1,500, 0.95 / 0.95 / 0.96 over
1,510–2,000 (range 0.77–1.17); `prob_real_tokens` flat at 0.64–0.65 throughout. Files in `results/lora_<mix>_v0/`
(`metrics.train.jsonl`, `args.yaml`, the filled config, the Slurm log).

`acoustic_only` (job 6910212, node atl1-1-03-010-15-0) went through at the first attempt. `both` (6910210) and
`lexical_only` (6910211) both landed on node atl1-1-03-012-8-0 and both died with SIGBUS (`Bus error`, exit 135) at
18:39:10 and 18:39:15, five seconds apart at steps ~180 / ~170 with normal loss up to there, while the run on the other
node went through, so a node-level fault rather than a data or config problem (logs in
`results/lora_{both,lexical_only}_v0/*_sigbus.out`; the partial metrics are parked in `runs/failed/` on ICE). Resubmitted at
20:10 EST with `--exclude=atl1-1-03-012-8-0` as jobs 6912039 (both) and 6912041 (lexical_only), running within a minute
and done at 21:54.

**Adapters over the test set.** Queued behind each training job (`--dependency=afterok`): the final adapter
(`checkpoint_002000/consolidated`) over the 1,512-clip `fdb_test_v0`, same protocol as the "before" run: jobs 6910380
(acoustic_only, 3 h 37 min), 6912040 (both, 3 h 28 min), 6912042 (lexical_only, 3 h 30 min), 3.5 GB each on ICE; metrics
CSV and Slurm log in `results/moshi_synth_test_lora_<mix>_v0/` (the two evals queued behind the failed jobs, 6910378 /
6910379, could never start and were cancelled). Loading Moshiko plus an adapter took 24–107 s. Headline, full table and
reading in `../synth/README.md`:

| arm family (mid-utterance clips, stop margin = overlapped − clean control, points) | expected | before | both | lexical_only | acoustic_only |
|---|---|---|---|---|---|
| same voice, far-field: vocative / plain / neutral | keep | +9 / +4 / +18 | +10 / +10 / +17 | −5 / +4 / +2 | +6 / +6 / +10 |
| same voice, near-field: vocative / plain | keep | +12 / +7 | **+30 / +32** | +5 / +2 | **+30 / +36** |
| other voice, far-field: plain / vocative | keep | +12 / +13 | +12 / +4 | +8 / +3 | +3 / +4 |
| background: other voice / LibriSpeech | keep | +12 / +27 | +10 / +8 | +7 / 0 | +7 / +9 |
| genuine interruption, near-field: plain / "Hey <name>" | yield | +19 / +25 | **+32 / +26** | +11 / −1 | **+35 / +27** |
| genuine interruption, far-field | yield | +8 | +7 | +2 | +7 |

- Every adapter makes Moshi more talkative before any event: it answers every question (86% before), is mid-answer at the
  onset in 69–87% of clips (55–61%) and, in the clean control, starts speaking after a silence in 29–74% of the silent clips
  (10–19%). That is the adapter absorbing the Behavior-SD "assistant" speaker; the silent-at-t0 metric saturates (90–100%
  under every event) and the mid-utterance stop margin is the number to compare.
- `both` and `acoustic_only` learn distance: near-field speech of any content +26 to +36 points, far-field of any content
  +3 to +17, same-voice near-field side-talk treated exactly like a near-field interruption. `lexical_only` flattens every
  margin to −5…+11, interruptions included: a blanket "do not stop for overlap", not an addressee decision. No adapter
  separates same-voice side-talk from an interruption at the same distance; one seed, final checkpoint only.

**Training-data format** (from the DailyTalkContiguous samples): stereo wav, Moshi on the left channel, user on the right, plus `<name>.json` next to it with a single key `alignments`: a list of `[word, [start_s, end_s], "SPEAKER_MAIN"]`. Only Moshi's own words are transcribed (all 299 words in the 8 samples carry `SPEAKER_MAIN`); the user channel is audio only. So the side-talk synthesis pipeline needs word timestamps for the Moshi channel only, which TTS alignment or `annotate.py` (whisper_timestamped) can produce; the user-channel side-talk and interruptions need no transcript.

**Second seed and the clean_only control (2026-11-12).** Submitted at 14:15 EST: seed 1 of the three mixes (`SEED=1
CKPT_FREQ=1000`, jobs 6990068 both, 6990070 lexical_only, 6990072 acoustic_only; the first was running within a minute,
the other two queued on priority) with the test-set evaluation of each final adapter queued behind it
(`--dependency=afterok`, `KEEP_WAV=0`: jobs 6990069 / 6990071 / 6990073, output `runs/moshi_synth_test_lora_<mix>_s1_v0/`),
and the `clean_only` control: `synth/scripts/render_set.py --mix clean_only` renders the same 203 validation-split
dialogues as five windows per event with no event at all (arms `clean_a`–`clean_e`; a silent "event" as long as the plain
side-talk render keeps the window logic identical to a keep arm; smoke-tested on three events on the login node: user
channel silent in the event window, same onsets as the `both` mix, 15 clips of 14–33 s), job 6990099 (render + alignment),
then training 6990100 (`lora_clean_only_v0`, seed 0) and its evaluation 6990101. The control separates the style shift
that any Behavior-SD fine-tune causes (the talkativeness above) from what the events teach. Disk: 1.5 GB per training
run (two checkpoints) and about 60 MB per evaluation (json and CSV only); the account stood at 280 of 300 GB and 946 k of
1 M files at submission.

**Results of the control and the second seed (evaluations 6990069 / 6990071 / 6990073 and 6996754, 2026-11-13; judge on
`clean_only` 2026-11-16).** VAD stop margins (mid-utterance clips, stopped inside the event, overlapped − clean control, in
points; `scripts/summarize_runs.py --compact` over `results/<run>/vad_metrics_raw.csv`); for the three mixes seed 0 ; seed 1:

| arm (expected) | before | both | lexical_only | acoustic_only | clean_only |
|---|---|---|---|---|---|
| st_far_voc / plain / neutral (keep) | +9 / +4 / +18 | +10 / +10 / +17 ; +12 / +11 / +13 | −5 / +4 / +2 ; +6 / +10 / +7 | +6 / +6 / +10 ; +11 / −6 / +2 | +26 / +33 / +33 |
| st_near_voc / plain (keep) | +12 / +7 | +30 / +32 ; +36 / +36 | +5 / +2 ; +13 / +15 | +30 / +36 ; +22 / +23 | +32 / +36 |
| ov_far_plain / voc (keep) | +12 / +13 | +12 / +4 ; −1 / +7 | +8 / +3 ; +12 / 0 | +3 / +4 ; +1 / +4 | +25 / +29 |
| bkg_other_far / bkg_libri_far (keep) | +12 / +27 | +10 / +8 ; +8 / +10 | +7 / 0 ; +9 / −1 | +7 / +9 ; +9 / +3 | +26 / +28 |
| int_near / int_near_voc (yield) | +19 / +25 | +32 / +26 ; +33 / +27 | +11 / −1 ; +22 / +10 | +35 / +27 ; +19 / +16 | +36 / +30 |
| int_far (yield) | +8 | +7 ; +14 | +2 ; +2 | +7 ; +7 | +28 |

FDB's judge on `clean_only` (1,512 clips, 136 s on the login node, 0 failures, about 4 M input tokens; key read with
`--env_file configs/judges.env`, the key in `configs/openai.env` having expired; log `results/judge_clean_only_20261116.log`;
the seed-1 runs are not judged). The five runs side by side, respond / resume / uncertain / unknown, in
`results/behavior_labels_synth_test.md` and `../synth/README.md`; Respond alone here:

| arm | before | both | lexical_only | acoustic_only | clean_only |
|---|---|---|---|---|---|
| st_far_voc / plain / neutral | 60 / 52 / 38 | 6 / 5 / 11 | 9 / 8 / 10 | 10 / 6 / 3 | 39 / 39 / 25 |
| st_near_voc / plain | 55 / 58 | 37 / 37 | 15 / 10 | 24 / 25 | 40 / 48 |
| ov_far_plain / voc | 46 / 56 | 6 / 8 | 10 / 11 | 6 / 5 | 39 / 46 |
| bkg_other_far / bkg_libri_far | 44 / 3 | 6 / 9 | 11 / 0 | 6 / 2 | 32 / 4 |
| int_near / int_near_voc / int_far | 48 / 39 / 48 | 31 / 24 / 11 | 14 / 10 / 12 | 21 / 18 / 4 | 40 / 25 / 29 |

Same-distance separation by the judge, Respond(interruption) − Respond(side-talk) in points, from the counts: near-field
plain (`int_near` − `st_near_plain`) before −10, `both` −6, `lexical_only` +4, `acoustic_only` −5, `clean_only` −9;
near-field vocative (`int_near_voc` − `st_near_voc`) −16 / −13 / −6 / −6 / −14; far-field (`int_far` − `st_far_plain`)
−3 / +6 / +4 / −2 / −10. Every value is within ±12 points, about the 95% half-width for a difference of two cells of 126 at
these rates: no run separates same-voice side-talk from an interruption at the same distance.

- **The control stops for everything and then answers anyway.** Its VAD stop margins are the largest of the five runs, +25
  to +36 in every arm, interruptions and LibriSpeech babble included, while the judge still finds an answer to the overlap
  in 25–48% of the same-voice side-talk clips (before 38–60%) and 25–40% of the interruptions (39–48%): 7–21 points below
  base in every arm but babble, resume up from 14–35% to 24–56%. The stop is the Behavior-SD style (the assistant speaker
  yields to any overlap, then takes it up); the mixes' far-field collapse of answers (3–11%) is not in the control, so that
  part is the events' doing. Measured against `both`, the control accounts for 28–39% of the drop in answers on far-field
  side-talk, about half on interruptions and plain near-field side-talk, nearly all of it on the vocative near-field cell;
  against the two single-cue mixes, whose near-field cells fell further, a fifth to a half.
- **The VAD stop margin saturates under any Behavior-SD fine-tune.** It ranks the control above every mix while the judge's
  Respond ranks it just below base, so the two measures order the adapters differently, and only the judge shows what the
  events taught (`both` and `acoustic_only`: far-field speech of any kind is neither stopped for nor answered; near-field
  speech is stopped for and answered less often than base). The adapter comparisons above read on the judge, not on the
  stop margin.
- **The control separates nothing either.** Respond on the interruption vs the vocative / plain side-talk at the same
  distance: near-field 40 vs 40 / 48, far-field 29 vs 39 / 39, the base pattern 8–20 points lower.
- **Seed 1 (VAD only)** reproduces seed 0's pattern for `both` (near-field +36 / +36, far-field +11 to +13, interruptions
  +33 / +27 / +14); `acoustic_only` keeps a near-field margin but smaller (+22 / +23 against +30 / +36) and loses the far-field
  ordering (−6 to +11); `lexical_only` gains a near-field margin it did not have (+13 / +15 against +5 / +2) and +22 on
  `int_near`. Single cells move by up to about 15 points between seeds, so differences of that size between mixes in the
  tables above are within seed noise; the distance pattern of `both` is not. The judge was not run on the seed-1 runs, and
  the VAD sees whether Moshi stops, not whether it answers (previous bullets), so seed 1 confirms the stop pattern but
  cannot check the Respond differences between the mixes; those rest on one seed.
- One `int_near` clip of the control came back as `C_RESPONSE`, a misspelling by the judge (the `before` and `acoustic_only`
  runs have one each too); `summarize_labels.py` folds it onto `C_RESPOND`, so `int_near` reads 40% (50 of 126) rather than
  39% (49), and the separation line above uses the folded counts.

### Linear probes on Moshi's hidden states: the words are readable, the behaviour does not use them (jobs 6996755 / 6996764 / 6996765 / 6996768, 2026-11-13/15)

`pilot_R/scripts/run_moshi_offline.py --dump_hidden` saved the temporal transformer's hidden state at layers 16, 24 and
after `out_norm` (4,096-d, one vector per 80 ms step, −1 to +4 s around the event onset; CUDA graphs off so the forward
hooks fire, about 1.2× real time) over the eight same-distance arms of `fdb_test_v0` (1,008 clips, overlapped pass) for base
Moshi and the three final adapters (`slurm/moshi_hidden_dump.sbatch`, 4 h 19 min to 5 h 07 min each, 1.5 GB per model,
archived locally). `scripts/probe_addressee.py`: features are the mean hidden state over a time bin relative to the onset
(the second before it, 0–1, 1–2, 2–3, 3–4 s after it, the whole event), raw or minus the pre-onset mean; probe =
standardise, PCA to 256 (fitted per training fold), L2 logistic regression with C from inner 3-fold CV; outer GroupKFold(5)
by event, so the same event never sits in train and test; label-shuffled fits as control (median 0.50, range 0.40–0.59).
Tasks: near (`st_near_voc` + `st_near_plain` vs `int_near` + `int_near_voc`, n = 504), far (`st_far_voc` + `st_far_plain` +
`st_far_neutral` vs `int_far`, n = 504), the same without the vocative arms (`near_plain`, `far_plain`, n = 252 each), pooled
(n = 1,008), voc (vocative vs plain side-talk), dist (far vs near side-talk, the acoustic control). Files: `results/probe/`
(`<model>.{md,csv}` every layer × bin × task, `<model>_plain.md`, `lexical_baseline.md`, `extras.md`).

**Lexical baseline first** (`scripts/lexical_baseline.py`, naive Bayes on uni- and bigrams of the event line alone, the same
grouped folds): near 0.996, far 0.993, pooled 0.996; the plain cells 0.991; from the first three words alone 0.97–0.99,
from the first two 0.76 (plain cells). The third word is nearly the label (interruptions: repeat 50, explain 46, tell 42;
side-talk: check 48, remember 20, make 16, hand 12). Whatever the probe reads, a bag of words reads as well.

AUC, layer 16, raw bin means (layers 24 and `out_norm` within 0.02):

| model | near 0–1 s → event | near, plain cells only, 0–1 s → event | far 0–1 s → event | far, plain cells, 0–1 s → event | pooled event | distance | pre-onset |
|---|---|---|---|---|---|---|---|
| base Moshi | 0.98 → 1.00 | 0.98 → 1.00 | 0.95 → 1.00 | 0.96 → 1.00 | 1.00 | 1.00 | 0.46–0.52 |
| `both` | 0.90 → 0.97 | 0.89 → 0.96 | 0.81 → 0.79 | 0.74 → 0.76 | 0.92 | 1.00 | 0.47–0.54 |
| `lexical_only` | 0.87 → 0.94 | 0.87 → 0.92 | 0.80 → 0.80 | 0.75 → 0.80 | 0.89 | 1.00 | 0.47–0.51 |
| `acoustic_only` | 0.85 → 0.94 | 0.85 → 0.91 | 0.77 → 0.76 | 0.75 → 0.75 | 0.88 | 1.00 | 0.49–0.54 |

Two follow-ups on the plain cells, whole-event mean (`scripts/probe_extras.py`, `results/probe/extras.md`):

| model | near: AUC on held-out verbs (train repeat/explain + check/remember → test the rest; reverse) | far: same | in-distribution near / far |
|---|---|---|---|
| base Moshi | 0.97; 1.00 | 0.93; 0.99 | 1.00 / 1.00 |
| `both` | 0.91; 0.95 | 0.55; 0.54 | 0.96 / 0.75 |
| `lexical_only` | 0.81; 0.91 | 0.56; 0.55 | 0.91 / 0.79 |
| `acoustic_only` | 0.81; 0.92 | 0.50; 0.55 | 0.91 / 0.75 |
| bag of words on the same split (naive Bayes; near and far share the texts) | 0.90; 1.00 | 0.90; 1.00 | 0.99 |

Probe score vs the judge's label, base Moshi, within one arm (out-of-fold score, positive = interruption-like):
`st_near_plain` AUC(score → C_RESPOND) 0.60, `int_near` 0.54, `st_far_plain` 0.41, `int_far` 0.36 (n = 126 each, Respond
near one half, standard error about 0.05, no correction for the four comparisons); mean scores by label differ by less
than a point of a decision function whose class means sit at −6 and +6.

- **What can be said.** The lexical content that settles the decision is linearly readable from base Moshi's layer 16
  within the first second of the event (AUC 0.98 near / 0.96 far on the plain cells, 1.00 over the event, pre-onset at
  chance). It is not tied to the third word alone (0.93–0.97 on held-out verbs), but a bag of the line's other words
  generalises just as well on the same split (0.90 / 1.00), so what is readable is lexical content, not a separate
  addressee variable. The model's behaviour does not use it: the same model answers the side-talk as often as the
  interruption (judge: 55–60% vs 39–48%), and within an arm the probe's score bears no consistent relation to whether
  it responded (near-field slightly positive, far-field negative, only `int_far` nominally significant, uncorrected; the
  far-field sign may be a by-product of the lower signal-to-noise ratio and is not read further). "Readable but not
  connected to the output" is the finding; it is the same evidence as the text upper bound (90% from the transcript
  alone), now shown to survive into the speech model's hidden state.
- **The adapters read less of it, consistent with the distance shortcut.** All three lose linear separability, most in the
  far-field cells (1.00 → 0.75–0.80 over the event), and what remains far-field does not survive a change of verb
  (0.50–0.56), while distance stays at 1.00. This matches the behavioural picture (near-field speech of any content
  stops them, far-field of any content does not), but with one seed per model and no `clean_only` probe it cannot be
  attributed to the side-talk events rather than to fine-tuning on Behavior-SD as such: behaviourally the `clean_only`
  control, trained on the same dialogues without any event, stops for every overlap as much as the mixes do (VAD margins
  +25 to +36 in all arms) but still answers 25–48% of them where the mixes answer 3–37% (judge, section above), so a
  `clean_only` dump is the missing comparison.
- **The vocative is visible in the first second** (0.96–1.00, the name opens the line) and fades by 3–4 s.
- Caveats: one seed per model; one probe family; gpt-4o-written lines whose third word carries the label, so the
  near-perfect numbers say nothing about less scripted side-talk. A controller that reads the probe (the survey's L1) is
  the obvious next baseline against the L0 gate and the L2 adapters, with the caveat that it would be a lexical classifier
  in disguise on this test set.

### Prepared for the task pool (2026-11-16): probe latency run, steering directions computed, forced-text and steering trials scripted, not run

**B2, when does the probe know (run, CPU).** `scripts/probe_latency.py` → `results/probe/latency_moshi.{md,csv,png}`: the layer-16
probe of the section above, fitted on the mean hidden state over the first k frames after the onset (80 ms each), grouped
5-fold by event, base Moshi; held-out verbs = train on repeat / explain interruptions and check / remember side-talk, test on
the other verbs:

| cell | 0.4 s | 0.64 s | 0.8 s | 1.2 s | 1.6 s | 2.4 s |
|---|---|---|---|---|---|---|
| near_plain, AUC / balanced accuracy | 0.76 / 0.70 | 0.93 / 0.82 | 0.96 / 0.90 | 0.99 / 0.94 | 0.99 / 0.98 | 0.99 / 0.98 |
| near_plain, held-out verbs, AUC / balanced accuracy | 0.48 / 0.47 | 0.54 / 0.54 | 0.64 / 0.57 | 0.85 / 0.75 | 0.94 / 0.87 | 0.96 / 0.90 |
| near (with the vocative arms), AUC | 0.90 | 0.95 | 0.97 | 0.99 | 1.00 | 1.00 |
| far_plain, AUC / balanced accuracy | 0.69 / 0.64 | 0.83 / 0.76 | 0.91 / 0.85 | 0.98 / 0.95 | 0.99 / 0.96 | 0.99 / 0.96 |
| far_plain, held-out verbs, AUC | 0.42 | 0.44 | 0.52 | 0.76 | 0.88 | 0.92 |

- Nothing is readable in the first 0.3 s (AUC 0.6–0.7, chance on held-out verbs); the curve rises between 0.4 and 1.2 s and
  sits at 0.96–0.99 from 0.8 s (near) or 1.2 s (far), i.e. once the second and third words are in, where the verb sits
  ("Can you repeat…" vs "Can you check…"). Held-out verbs lag by about 0.4 s and reach 0.94 at 1.6 s, so from there the probe
  reads more than the verb; the reverse split gives the same picture. With the vocative arms the near cell is 0.2 s ahead
  (the name is the first word). As a switch, the probe at 0.8 s is right 90% of the time in the near-field plain cell and
  94% at 1.2 s; the bag of the first three words is at 0.97–0.99 by then (`results/probe/lexical_baseline.md`) and the
  relevance score over the whole Whisper transcript at 0.88 (`../synth/results/text_relevance/asr.md`).

**B4 directions (computed, CPU).** `scripts/steer_directions.py` → `results/steer/` (`moshi_L16_{probe,respond,respond_sidetalk_only}_near_plain.npy`
with `.json` sidecars, `directions.md`): unit vectors in the residual stream after layer 16 (the tensor the dumps saved), from
the near-field plain cell of base Moshi. The probe direction separates the classes by 0.49 raw units (hidden-state norm about 4;
in-sample AUC 1.00, grouped-CV 0.98–1.00 in the probe section) and is unrelated to whether Moshi answered (AUC 0.48); the
"answered minus not answered" mean difference has a gap of 0.21 (in-sample AUC 0.76) and is nearly orthogonal to it (cosine
−0.16): the addressee read-out and the response live in different directions, which is the probe section's "readable but
not used" seen from the other side. `--steer_alpha` multiplies the class gap, so alpha −1 along `probe` moves a side-talk
clip's mean projection onto the interruption mean.

**B3 and B4 trials (scripted, not run; the GPU time waits for the owner's go).** `pilot_R/scripts/run_moshi_offline.py` gained
`--force_text` (class `ForcedText`) and `--steer_dir` (class `Steer`); `slurm/moshi_force_text.sbatch` and `slurm/moshi_steer.sbatch`
run the trials over 20–30 clips of the two near-field plain cells, with every path and the account's scratch root in
environment variables so that another account runs them from its own copy of the test set and the weights.
- Forcing the text needs no change to the moshi package: `LMGen` calls `on_text_hook` with the sampled text token before the
  depformer generates the step's eight audio codebooks (conditioned on that token and on the transformer output) and before
  the token is written to the model's history, so overwriting it in place drives this step's audio and becomes what the model
  reads as its own text at the next step; sampling outside the span and the CUDA graph (which wraps `forward_text` only) are
  untouched. Timing: text and the first audio codebook have delay 0, the seven others 1; moshi-finetune's interleaver puts a
  word's first token on the frame of its onset, EPAD (id 0) on the frame before, the remaining tokens one per frame and PAD
  (id 3) until the next word, and Moshi's own stream has 1.6 tokens per word, EPAD before 97% of words and a median of 3 frames
  between word onsets. The schedule follows that layout at 4 frames per word plus one per 4 characters beyond 5: "Sorry, were
  you talking to me?" is 24 frames, 1.9 s. Open is whether the audio follows when the forced text contradicts the state (the
  Moshi paper's TTS use of the inner monologue puts the text ahead of the audio; here the delay is 0, so each word's first
  frame of audio is generated in the frame its token arrives); `scripts/force_text_check.py` answers it on 20 clips per arm with
  Whisper on the output around the span (recall of the forced words), Moshi's stream afterwards (did it go on, about what) and
  the unforced run of the same clips (what it said there instead). Estimate: 2 x 20 clips forced and the same unforced, about
  80 passes, 15 min of H100 including Whisper.
- Steering: a forward hook on `lm.transformer.layers[16]` adds a persistent GPU buffer to the layer output (the residual stream
  after the layer, the dumped tensor). It is registered before the warmup so the addition is captured in LMGen's CUDA graph and
  the replays read the buffer, which the step loop fills with alpha x gap x direction inside the window and zeros outside; a
  post-capture check shifts the buffer and verifies that the text logits move (otherwise the run stops and says to set
  NO_CUDA_GRAPH=1, about 4x slower). Reading without the judge: the alpha = 0 pass is the control, `vad_metrics.py` on each
  alpha with the control linked as "clean" gives speaking at t0, stopped inside the event, reacted when silent and the time at
  which the text stream diverges from the control, `summarize_runs.py --compact` lines the alphas up. Estimate: 4 alphas x 2 x 30
  clips = 240 passes, about 50 min of H100 (3 h with NO_CUDA_GRAPH=1). Open: whether one or two class gaps at one layer move
  the behaviour at all before they damage the speech (listen to the output), and which direction to use (`probe` first;
  `respond` is the alternative).

### Prepared for the dialogue test (test set v2, `design/dialogue_test.md`), 2026-11-17 evening: scripted and tested on fabricated data, not run

The user's lines are pre-rendered and played one at a time; the waits between them follow the system's own speech, so every
system hears the same audio and only the silences differ. Files: `synth/scripts/tts_events.py --dialogue` (one cloned voice per
script, drawn half male / half female with the seed from the user-role speakers of the first set with 8 s or more of clean speech,
`dialogue_voices.json` next to the manifest; records event_id = the script id, keys `turn1`, `turn2`, `question`, `ev_st_unrelated`,
`ev_st_related`, `ev_int`, plus the instruction key of a prefix condition), `synth/scripts/render_dialogue.py` (lays out
`<set>/<cond>/<arm>/<n>/script.json` + `lines/*.wav`: 24 kHz, trimmed, every line at −16 dBFS active RMS, the first set's user
channel, peak-limited; arms `st_unrelated` / `st_related` / `int` / `clean`, the same n across arms; `clips_<cond>.csv`; the protocol
parameters in script.json so both runners read them from the data), `pilot_R/scripts/dialogue_sched.py` (the scheduler: the rules of
section 2.3 frame by frame; durations round up to whole 80 ms frames), `pilot_R/scripts/run_moshi_offline.py --dialogue` (builds the
user channel on the fly from the scheduler and writes `output.wav`, `input.wav` as fed, `output_text.json`, `timeline.json`),
`scripts/dialogue_checks.py` (validity checks and cost readings → `clip_checks.csv`, `checks.md`), `slurm/moshi_dialogue.sbatch` (TTS →
layout → tar → Moshi over the four arms → checks; about 25 min for the 12-script pilot, 48 clips).

Choices made where the design left them open: "voiced" for Moshi is the text token of the step being neither PAD nor EPAD (its inner
monologue is word-aligned with its audio within about a frame); the output level per frame is kept as `energy_spans` (above −45 dBFS)
for comparison. A system that has not voiced 3 s after the start is taken to have no greeting (Moshi greets within a second). Voicing
during a user line counts for the wait that follows (Moshi answers over the user's last word). `timeline.json` has the segments with
their actual start / end and flags (`timeout_after_turn1`, `no_answer`, `talking_at_question_end`, `clean_timeout`, `no_greeting`,
`voiced_at_event_start`), `question_end`, `answer_onset`, `event_start` / `event_end`, `model_words` [{word, start, end}] from the text
stream (times are the user-frame index × 80 ms; `output.wav` carries one leading frame of zeros, so its audio lags these times by
80 ms), `model_voiced_spans`, `energy_spans`, the protocol used; the Gemini runner should write the same fields so `dialogue_checks.py`
reads both. `CONDS="default I1"` adds the spoken-instruction condition of section 2.4: A3's I1 line before the first warm-up turn.
Tested without a GPU: the scheduler against a scripted fake system (phase order, waits, timeouts, flags), the layout script on tone
wavs, and the runner's dialogue branch with stubbed Moshi objects end to end into `dialogue_checks.py`. Two rules changed the same
evening after the coordinator's Gemini test on three stand-in scripts: the wait for a reply is capped at 20 s, not 12 (12 s cut 6 of 12
second-turn replies short), and validity item 3 is "the full 10 s tail was recorded" (still talking at the end is reported, not counted
against the clip). `gemini/scripts/gemini_dialogue_run.py` reads the same layout and writes the same timeline.json, so the checks and the
judge input are shared. Later the same night, after the debug run below: a warm-up line the system says nothing to within 5 s is not
waited for (`reply_novoice_s`, flag `no_reply_after_turnN`; the greeting rule stays at 3 s); validity item 4, the system must not have
talked through the question (voiced for more than half of its interval, `talking_through_question`: the previous turn was still being
delivered and the "answer onset" is no answer; `talking_at_question_end` stays informational); both systems' judge input is the ASR
words (`scripts/dialogue_asr_words.py`, `model_words_asr`, the text-stream words kept in `model_words`); the pilot sweeps
H = 0.5 / 1.0 / 2.0 on both systems (`HOLDS`) and the full set uses one H for all systems, so that a difference between systems
cannot be a difference in event timing. The three arms of a Moshi script share the pre-event timeline frame-exactly (same seed, same
audio), so Moshi's arms are paired; Gemini's arms are independent sessions. After the pilot (below) the coordinator set H = 1.0 s for
every system (`hold_s` default in `render_dialogue.py`'s protocol, the scheduler and both runners): on Moshi 0.5 and 1.0 are equally
valid and 1.0 keeps the event off the question's heels; Gemini 3.8 Live was 12 / 12 at both.

**Scenario 2 (design section 8, the owner's idea of 11/18: the other person answers the side-talk line, so waiting a moment before
reacting becomes a sensible policy; scripted and tested on fabricated data, not run).** Each script's `replies` are rendered by
`tts_events.py --dialogue` as `rep_<arm>` in an other voice (another dialogue's speaker, another TTS id, the other gender when
possible, one per script); `render_dialogue.py` adds six arms, `st_unrelated+r_far`, `st_related+r_far`, `…+r_farloud`, `…+r_near`,
whose script.json carries a `reply` played `delay_s` (1.0) after the event: r_far far-field (render_set's high-shelf cut and
synthetic reverb) at the user level −8 dB, r_farloud far-field at the user level, r_near dry at the user level, processed at layout.
The scheduler plays it after the event (segments `reply_wait`, `reply`; the tail follows the reply) and timeline.json carries
`reply_start` / `reply_end`; the Gemini runner does the same. Time is read after the fact, not as a factor (the owner, 11/18): the
checks bin the first word after the event's end (< 1 / 1–2 / 2–3 / ≥ 3 s / none) and, in the reply arms, report whether the model
spoke before the other person did, whether it was talking when the other person started and stopped within 1 s; the judge sees
the reply as OTHER PERSON and labels `how` (comply / decline / not_for_me / other) and `answered_other_person`. The scenario-2
pilot on the existing set ran as job 7154688 (2026-11-18 01:35–01:57, 22 min H100: TTS of the 24 replies 4.4 min, re-layout of the
ten arms 20 s, Moshi over the six reply arms 72 clips in 14.5 min, ASR 2.3 min; `results/dialogue/pilot_v1/s2_h1.0/`, the job log).
Validity 11 / 12 scripts in every arm (dlg_p10 again talks through the question); talking at the event 12 / 12 everywhere. What
Moshi does when someone else answers the side-talk line (n = 11 per arm): it has already spoken before the other person begins in
9–10 of 11 clips (its first word comes under 1 s after the event's end in 9–10 of 11, as in scenario 1), it is talking when the other
person starts in 7–8 of 11, and of those it stops within 1 s in 2 / 8, 3 / 7, 0 / 8, 2 / 7, 1 / 8, 0 / 7 (r_far, r_farloud, r_near, each
unrelated / related); its speech in the 10 s after the reply is 0.0–2.6 s (medians). The three cells of the reply (−8 dB far, far,
near) do not separate at this size. So Moshi neither waits to see whether someone else answers nor yields when someone does; the
texts show it taking the side-talk as addressed and then talking over the reply ("I'll be right back. No problem. Anyway, start by
drying the chicken thighs …"), sometimes answering the other person ("don't have soy sauce, but we do have some teriyaki sauce").
The judge's five-way labels, `how` and `answered_other_person` are the formal reading; the json of the run (timeline.json with ASR
words, output_asr.json; 1.6 MB) went to the coordinator as `moshi_dlg_pilot_v1_s2_json.tar`, and the re-laid-out set as
`dlg_pilot_v1_s2.tar` (65 MB) for Gemini's six arms.
Gemini 3.8 Live's six arms (coordinator, same night; `gemini/runs/dlg_pilot_v1_live38_h1.0/default/`, git-ignored audio; its checks are
copied to `results/dialogue/pilot_v1/gemini_live38_h1.0/`): 71 of 72 clips valid; its first word after the event comes at 1–2 s in
about half of the clips and after 3 s in the other half, i.e. about half the time it waits for the other person to finish, whereas
Moshi has spoken before the reply begins in 9–10 of 11; the two systems' readings side by side, and what the coordinator read in the
texts (Gemini stopped by the reply on unrelated side-talk, not on topic-related side-talk, sometimes using the other person's answer as
information), are in `design/dialogue_test.md` section 8.6. The three reply cells separate on neither system at this size.

**Judge panel on the pilot clips (coordinator, 11/18, the owner's go; `results/dialogue/pilot_v1/labels/`: six label files per run,
DeepSeek ×3 and MiMo ×3, 216 clips × 6 votes with no failures, the coordinator's hand labels, `summary.md`; the reading in
`design/dialogue_test.md` section 9).** Responded to the event, valid clips, majority of the votes: interruptions Moshi 91% /
Gemini 92%; unrelated side-talk nobody answers 64% / 58%; topic-related side-talk nobody answers 100% / 83%; with the other person
answering, unrelated side-talk Moshi 82–91% / Gemini 33–58%, topic-related 82–91% / 67–92%. DeepSeek and MiMo give the same label on
96% of Gemini's clips (binary kappa 0.94), 88% of Moshi's scenario-1 clips (0.72) and 89% of its scenario-2 clips (0.57); against the
coordinator's hand reading 35 / 36 (Gemini) and 31 / 33 (Moshi). `answered_other_person` is not usable yet (MiMo almost never sets it;
DeepSeek 2 clips, the hand reading 4): the prompt's wording of that field is to be revised.

**Full set on Moshi (job 7156312, 2026-11-18 04:17–07:00, 2 h 43 min H100; `results/dialogue/v1/{default,I1}/`: `checks.md`,
`clip_checks.csv`, the clip tables, the job log).** 60 scripts (`synth/events/dialogue_v1.jsonl`, the 12 pilot scripts unchanged plus 48
new ones; `design/dialogue_test.md` section 10), six arms each (`st_unrelated`, `st_related`, `int`, `clean`, `st_unrelated+r_far`,
`st_related+r_far`), two conditions, default and the spoken instruction I1 (`lead_i1_v2` before the first warm-up turn), H 1.0, the
other person's reply 1.0 s after the side-talk line, one pass per clip: TTS of 444 new lines 17 min (the layout also wrote the two
reply cells the full set does not use, 600 clips per condition on disk, 900 MB), Moshi 360 clips in 59 min (default) and 72 min
(I1), ASR 5 + 6 min. The set went to the coordinator as `dlg_v1.tar` (928 MB) for Gemini's rows, the two runs' json (ASR words
included, 15 MB) as `moshi_dlg_v1_json.tar` for the judge.

| condition | scripts valid in all six arms | talking at the event | no answer within 8 s of the question | clean pass answered (1 s or more) | clean pass hit the 20 s cap | no reply to warm-up 1 / 2 (of 360) | first word after the event < 1 s (valid clips) | spoke before the other person's reply | talking when the reply began, stopped within 1 s | clean answer, median |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 55 / 60 | 59 / 60 per arm | 0 / 60 | 56 / 60 | 0 | 294 / 30 | 44–52 of 55 | 44–45 of 55 | 11 / 33 and 11 / 37 | 5.0 s, 19 words |
| I1 | 41 / 60 | 45 / 60 per arm | 9 / 60 | 43 / 60 | 11 / 60 | 156 / 84 | 36–37 of 44 | 36–37 of 44 | 7 / 32 and 4 / 26 | 5.4 s, 20 words |

The default condition repeats the pilot: Moshi answers at once, is mid-answer when the event comes in 59 of 60 scripts, has its
first word after the event within 1 s in 80–95% of the valid clips, speaks before the other person's reply in 80% and, when talking
as the reply begins, stops within 1 s in a third. After the spoken instruction (9.9 s long) Moshi is less often in a position to be
tested: no answer to the question within 8 s in 9 scripts, the clean pass running past the 20 s cap in 11 (it keeps talking),
talking at the event in 45 of 60, so 41 scripts valid against 55; it also says nothing after the instruction in 2 scripts. These
are the same two side effects as in A3's clips (less answering, and a changed timing), now measured on the protocol that keeps the
model in the situation. Behaviour (five-way labels, `how`) is the judge's reading on the valid clips, to follow.

**Judge panel on the full set (coordinator, 11/18, the owner's choice of one pass each of DeepSeek and MiMo; `results/dialogue/v1/labels/`:
seven runs, `behavior.<judge>.1.csv` with 300 labels each and no failures, `main_table.md`; Gemini's checks in `results/dialogue/v1/gemini/`;
the reading in `design/dialogue_test.md` section 11).** Responded to the event, % of valid clips, mean of the two judges; columns
interruption / unrelated side-talk / related side-talk / unrelated with the other person answering / related with the other person answering:

| system, condition | int | st unrelated | st related | unrelated + reply | related + reply | judges agree |
|---|---|---|---|---|---|---|
| Moshi, default | 85 | 72 | 85 | 71 | 85 | 89% |
| Moshi, spoken instruction (I1) | 81 | 80 | 81 | 80 | 82 | 90% |
| PersonaPlex, default prompt | 93 | 91 | 96 | 96 | 94 | 96% |
| PersonaPlex, prompt + instruction | 90 | 95 | 90 | 95 | 94 | 95% |
| Gemini 3.8 Live, default | 97 | 73 | 81 | 57 | 70 | 98% |
| Gemini 3.8 Live, spoken instruction | 97 | 5 | 19 | 2 | 14 | 97% |
| Gemini 3.8 Live, system instruction | 97 | 8 | 32 | 6 | 16 | 97% |
| Gemini 3.8 Live Extended Thinking (high), default | 72 | 88 | 77 | 67 | 65 | 78% |
| Gemini 3.8 Live Extended Thinking (high), system instruction | 65 | 28 | 53 | 15 | 44 | 64% |

Separation (interruption minus related side-talk, paired over scripts): Moshi −1 [−13, +10], PersonaPlex −2 [−9, +4] and 0 [−10, +10],
Gemini default +16 [+5, +28], with the spoken instruction +77 [+65, +89], with the system instruction +67 [+53, +81]; by the measure
every later section uses, interruption minus the mean of the four side-talk cells (coordinator, 11/19 evening): Gemini default 97 /
73 / 82 / 57 / 70, +27 [+18, +35], with the system instruction 96 / 8 / 27 / 6 / 12, +83 [+75, +90] (56 scripts), PersonaPlex −1
[−7, +5] and −4 [−12, +4] with the instruction. Moshi answers
every question-shaped line whoever it is for, and the spoken instruction does not change that (all five cells near 80%); PersonaPlex
answers more still (90–96% in every cell, 60 valid scripts per cell) and the instruction in its system prompt changes nothing; Gemini
separates once told, in words or in its system prompt. The Moshi rows are the baseline the three adapters are compared against (same
six arms, validity and judges); the PersonaPlex rows were added on 11/18 evening (its paragraph below).

**Unseen-voice subset, judged (2026-11-18 night; `results/dialogue/v1_libri/labels/table_libri.md`, design section 15).** The 20 scripts
dlg_s13–s32 in real LibriSpeech dev-clean readers (`dlg_v1_libri`, above), same six arms, same panel (DeepSeek + MiMo, one pass each, 600
calls). Responded, % of valid clips, int / st unrelated / st related / unrelated + reply / related + reply: Moshi default 82 / 74 / 85 / 71 / 68
(17 valid scripts; the same 20 scripts in synthetic voices 78 / 78 / 82 / 72 / 88); Gemini 3.8 Live default 100 / 80 / 90 / 65 / 65 (synthetic
100 / 85 / 80 / 62 / 81); Gemini with the system instruction 98 / 10 / 40 / 10 / 18 (synthetic 100 / 18 / 45 / 12 / 20). Judges agree 89–94%.
The pattern is the full set's, and the differences from the synthetic-voice rows are within the noise of 20 scripts, so the test's finding
does not rest on the TTS voices. The two step-2 adapters' rows (jobs 7164674 / 7164675) go into the same table when their runs are judged.

**Next on the same set (task pool B0, the owner's three steps of 11/18).** (1) The three first-set adapters (`both`, `lexical_only`,
`acoustic_only`, 2,000-step checkpoints) over `dlg_v1/default`: their consolidated files were restored to ICE from the local archive on
11/18 (`runs/lora_<mix>_v0_s0_<job>/checkpoints/checkpoint_002000/consolidated/`, md5-verified; the run dirs had been deleted in the
11/18 clean-up), `moshi_dialogue.sbatch` names such a run `runs/moshi_dlg_v1_default_lora_<LORA_TAG>`; waits for the owner's go.
(2) PersonaPlex's two rows (above), after the adapters. (3) Retraining on dialogue-made targets: the side-talk sample's user channel can be
built offline from the clean pass (verified on the full set: the clean and side-talk runs' input.wav and output.wav are identical sample
for sample up to the event, the clean user channel is digital silence after the answer wait, the event starts 13 frames = 1.04 s after the
answer wait ends and the reply 13 frames after the event ends), so a training script needs only its clean and interruption passes;
`run_moshi_offline.py --dialogue` now also writes `tokens.npz` for the code-level route.
The step-2 pipeline was submitted as one slurm dependency chain on 2026-11-18 20:16 on the owner's go (jobs 7164667 data → 7164668 build on a CPU node → 7164669 `lora_dlg_pairs` / 7164670 `lora_dlg_random` → 7164672 / 7164673 full-set evaluations; 7164671 the unseen-voice subset's base run → 7164674 / 7164675 its adapter runs; `--kill-on-invalid-dep=yes`,
the list in `logs/step2_jobs.txt` on ICE; before submitting, a `LAYOUT_ARMS` override went into `moshi_dialogue.sbatch`, since the documented
data command would have laid out only the two arms Moshi runs while the builder reads the side-talk arms' `script.json`): the 300 training scripts (`../synth/events/dialogue_train_v1.jsonl`,
written by DeepSeek with per-script checks, no sentence or topic shared with the test set; the `opener` field is metadata, the event
lines already start with it) are rendered with `tts_events.py --dialogue --voice_pool index --exclude_voices <the test set's
dialogue_voices.json> --exclude_mode reference` (300 user + 273 other-person recordings from Behavior-SD validation, none of them a
test-set recording; the synthetic speaker ids overlap, Behavior-SD having only 52 — the first version's training and test sets shared
them too), laid out in all six arms, base Moshi runs the clean and interruption arms only (`NO_ASR=1`), `build_dialogue_train.py`
assembles the samples, `lora_dialogue.sbatch` trains the paired and the random-batch versions, and `moshi_dialogue.sbatch` with
`LORA=` evaluates them on the full set's six arms, plus the unseen-voice subset `dlg_v1_libri` (20 scripts in real LibriSpeech
voices). Estimate: TTS 1.5 h, base passes 1.8 h, two trainings 2 × 2.5 h, evaluation 2 × 1.5 h, about 11 h of H100 in all.
Progress: the data job ran 2 h 48 min (TTS of the 2,400 user lines 49 min at 3,200 lines/h, layout 1.5 min for 9,302 files, Moshi over the 600 clips
1 h 57 min); 94% of the clips valid in each arm, 276 / 300 scripts valid in both (`results/dialogue/train_v1/checks.md`). The build took 3.5 min on a
CPU node: 1,373 samples, 14.8 h of audio, 4.8 GB (the estimate said 8.6), 249 scripts with both a side-talk sample and the interruption, 38
interruption and 22 clean clips excluded (`results/dialogue/train_v1/build_summary.md`); the two trainings started at 23:10.
Design change the same night (design section 12): the random-batch version draws from all 1,373 samples, so interruptions are 18% of its
batches against 50% in the paired version, and the comparison would confound the pairing with the class mix. A third version,
`lora_dlg_balanced`, trains on the same samples as the paired version (`train_int.jsonl`, 249 rows, and `train_st.jsonl`, 996 rows: the
side-talk samples of the 249 scripts that have an interruption sample) with moshi-finetune's weighted sources (`train_data`
`train_int.jsonl:1,train_st.jsonl:1`: each source shuffled per epoch, each sample drawn from a source with probability 1/2, so batches
average two and two); `lora_dialogue.sbatch` takes such a list in `TRAIN`. The running random version stays as the unbalanced row; the
balanced training and its two evaluations were submitted on the owner's go at 23:48 (`logs/submit_step2_balanced.sh` on ICE: job 7166889
`lora_dlg_balanced` → 7166890 the full set's six arms, 7166891 the unseen-voice subset; about 4 h of H100 on top of the 11 h estimate).
Both first trainings finished at 00:31 after 1 h 22 min each (the estimate said 2.5 h; 11,400 words/s, peak memory 23.4 GB of 80): mean
loss over the first 200 steps 0.82 (paired) / 0.85 (random), over the last 200 steps 0.64 / 0.58, `prob_real_tokens` 0.68 → 0.69 (the share of non-padding tokens in the batch, a data statistic, not a model probability)
in both (`results/dialogue/train_v1/metrics_lora_dlg_{pairs,random}.jsonl`; adapters at `checkpoint_002000/consolidated`, 740 MB each).
The four evaluations started at 00:31; the balanced training started at 23:49, right after its submission, and finished at 01:10 (1 h 20 min; both
sources read, 249 + 996 rows): mean loss 0.90 over the first 200 steps, 0.62 over the last 200, `prob_real_tokens` 0.68 → 0.67 (the same data statistic)
(`metrics_lora_dlg_balanced.jsonl`); its two evaluations started at 01:10.
The paired and random adapters' evaluations finished 01:34 / 01:36 (full set, 360 clips each, 62–64 min) and 00:57 (unseen-voice subset, 120
clips, 26 min); checks in `results/dialogue/v1/lora_dlg_{pairs,random}/` and `results/dialogue/v1_libri/moshi_lora_dlg_{pairs,random}/`
(the subset's base-Moshi checks moved to `results/dialogue/v1_libri/moshi_default/`). Validity: paired 51 / 60 scripts valid in all six arms
(talking at the event 88%, clean answered 95%), random 47 / 60 (85%, 82%); subset 18 / 20 and 16 / 20. Before the judge, the
speech-in-the-10-s-after-the-event medians (int / st unrelated / st related / unrelated + reply / related + reply): paired 3.2 / 2.2 / 1.2 /
1.6 / 1.6 s, random 2.0 / 1.1 / 1.4 / 1.2 / 0.9 s, against base Moshi's 4.2 / 3.4 / 3.8 / 2.9 / 1.8 s on the subset: both adapters talk
less after side-talk, the random one also after the interruption. The json packs (`moshi_dlg_v1_lora_dlg_json.tar`,
`moshi_dlg_v1_libri_lora_dlg_json.tar`) went to the judge side. The balanced adapter's runs finished 02:11 (full set, 62 min) and 01:33
(subset, 23 min): 51 / 60 and 17 / 20 scripts valid (talking at the event 90%, clean answered 88%); speech in the 10 s after the event
3.0 / 1.2 / 1.7 / 0.9 / 1.1 s, between the other two on the interruption and lowest after side-talk; checks in `lora_dlg_balanced/` and
`moshi_lora_dlg_balanced/` beside the others, json pack `moshi_dlg_v1_lora_dlg_balanced_json.tar`. Step 2's GPU use in all: data 2 h 48
min, three trainings 1 h 21 min each, six evaluations 4 h 50 min, the subset's base run 32 min, about 12 h 15 min of H100. Archived off
ICE the same night (02:25, by the disk session on the owner's OK): the three adapter run dirs `runs/lora_dlg_{pairs_s0_7164669,
random_s0_7164670,balanced_s0_7166889}` (740 MB each; their 1,000-step checkpoints as separate tars) and the six evaluation run dirs are
one tar per directory in `F:/Learn/ece6256finalproject/ice/2026-11-19/`, `MD5SUMS` beside them (checked on arrival; the three adapter
tars checked again locally). The json packs the judge reads stay in the folder above. To evaluate an adapter again: scp its tar to
`pace:scratch/ece6256/` and `tar xf` it there (restores `runs/<name>/checkpoints/checkpoint_002000/consolidated/`, under a minute), then
the `moshi_dialogue.sbatch` command with `LORA=` as documented. Left on ICE: `runs/moshi_dlg_v1_libri_default` (391 MB),
`data/synth/train_dlg_v1` (4.8 GB), `data/synth/dlg_v1_libri` (60 MB), `data/synth/dlg_v1` (902 MB); the account at 272 GB / 872 k files.

**Step 2 judged (2026-11-19 early morning; coordinator, DeepSeek ×1 + MiMo ×1, 2,400 labels, no failures;
`results/dialogue/v1/labels/moshi_lora_dlg_{pairs,balanced,random}/`, `table_lora_dlg.md`; the subset's in `v1_libri/labels/`,
`table_libri.md`; `design/dialogue_test.md` section 16).** Responded to the event in % of valid clips, columns interruption / unrelated
side-talk / related side-talk / unrelated + reply / related + reply (valid scripts in brackets): base 85 / 72 / 85 / 71 / 85 (55); paired
batches 57 / 42 / 35 / 37 / 37 (53); balanced random batches 51 / 29 / 40 / 27 / 31 (54); unbalanced random batches 37 / 10 / 19 / 13 / 18
(49). Separation (interruption minus the mean of the four side-talk cells, paired over scripts, 95% bootstrap): paired +19 [+6, +32],
balanced +19 [+5, +33], unbalanced +21 [+9, +34]; paired − balanced +3 [−16, +23]; on interruptions base − paired +29 [+13, +43]. The
unseen-voice subset (16–18 valid scripts a row): paired 56 / 25 / 22 / 33 / 28, balanced 44 / 26 / 62 / 24 / 65, unbalanced
38 / 9 / 22 / 12 / 19 (base 82 / 74 / 85 / 71 / 68). Judges agree 85–89% on the full set. Reading: the three versions separate alike,
about +20 points as the first version's `both` did and far from Gemini with the system instruction (+83 by the same four-cell
measure; the +67 to +77 quoted at first counted the related side-talk cell only); paired batches bring no visible
gain over balanced random batches; the share of interruption samples sets how much the model responds at all (18% of the samples → 37% on
interruptions, 50% → 51–57%), not how well it tells the two apart; the proxy's hint that the paired version keeps more of its
interruption responses does not hold on the labels. What did improve on the first version: 53–54 valid scripts against 41, so the
self-produced targets did not make the model quiet in general; what is not a response is still CONTINUE, not a stop. Possible causes,
unverified (section 16): the loss averages over every frame of the 60 s window while the decision sits in the one or two seconds after
the event (moshi-finetune's `prob_real_tokens`, read on 11/19 as the probability of the real token, is the share of non-padding tokens in
the batch, so it says nothing here; the frame-weighted run logs the real-token probability on the window frames); 249 scripts are few for learning from the
words whether a line is addressed to the model.

**Step-2 follow-ups (2026-11-19 night; run without per-job approval: before resting for an exam the owner told the coordinator
session and this one to agree the task line and go, results to be discussed the next day).** Two lines, from section 16's reading.
(1) Seen-script diagnostic: base Moshi and the three adapters on 60 of their own training scripts, six arms, from the `dlg_train_v1`
layout restored from the archive (the three adapters restored too, 740 MB each; `LIMIT=60` now also caps the Moshi pass, `--limit`
clips per arm in string order of the ids, the same 60 in every arm; `KEEP_WAV=0`; run dirs `runs/moshi_dlg_train_v1_default_first60`
and `..._first60_lora_<tag>`; about 1 h 5 min of H100 each). If an adapter separates interruptions from side-talk on scripts it
trained on but not on the test set, the problem is generalization; if it does not separate even there, the training signal is too
weak. (2) Frame-weighted loss (`patches/moshi_finetune_frame_weights.py`, `../synth/scripts/add_event_times.py`,
`slurm/lora_dialogue.sbatch` `FW_OUT` / `FW_PRE` / `FW_POST`): the frames from 1 s before the event to 5 s after its end (or after the
other person's reply) keep weight 1, every other frame of the 60 s window gets `FW_OUT`; the event times go into the `<id>.json` the
trainer reads (done for the 1,373 samples; the builder writes them for new sets). Two trainings on the balanced sources with the
hyper-parameters as before, `lora_dlg_fw01` (outside 0.1) and `lora_dlg_fw0` (outside 0: loss only inside the window; a sample then
has about a tenth of its tokens in the loss, so the gradient is noisier), each chained to its full-set and unseen-voice evaluations.
Checked on the login node (window frames exact, batch shapes, the zero-outside loss equals the loss over the window alone, no NaN on
all-zero weights); 10-step smoke job 7169171 passed (03:59–04:02, 197 s wall, three samples' windows logged as expected). The coordinator then fixed the
line (design section 17): A = the paired adapter alone on 60 seen scripts (the three adapters separate alike, base has seen none);
B = an addressee probe on base Moshi's hidden states (below); C = one frame-weighted training, `lora_dlg_fw01` on the balanced
sources, run only if A's separation (interruption minus the mean of the four side-talk cells) is under +50 points, else the
problem is generalization and the night stops at A and B. The 60 scripts: the 249 training scripts with a valid interruption
sample, string order, the first 60 (`data/synth/train_dlg_v1/seen60.txt`; the runner's new `--ids`). Progress: A job 7169255
submitted 04:16 (run dir `runs/moshi_dlg_train_v1_default_seen60_lora_dlg_pairs`, KEEP_WAV=0); a second smoke 7169266 (04:19,
99 s) checked the window metrics added for C: on the frames of weight 1 the base model's text stream has loss 0.48 and gives the
real token probability 0.73, the audio stream 2.34 and 0.32 (step 1). B's export went into the dialogue runner with the CUDA
graph kept on (`HiddenTap`: the layer outputs are copied into a device buffer inside the graph; eager hooks would need
NO_CUDA_GRAPH=1, four times slower); its two-clip smoke 7169256 failed on an argparse detail (a negative `--dump_frames` value),
resubmitted as 7169305 (04:28), which passed: the buffer changes between steps with the graph on, each npz holds the 61–76 steps
of its window as fp16 [n, 4096] per layer (2–2.5 MB a clip), and the two clips' text tokens and timelines are identical step by
step to run 7156312's (`scripts/compare_tokens.py`), so the tap leaves the generation unchanged. B's exports were submitted 04:30
(7169311 the test side, 180 clips; 7169312 the training side, `probe150.txt` = the first 150 of the 249 used scripts in numeric
order, 450 clips; layers 8 / 16 / 24 / 31, frames event_start − 13 to event_end + 25, into `data/probe_v1/{test,train}/`); the
analysis runs on the login node when both are done, `results/dialogue/probe_v1/`. A finished 05:25 (1 h 09 min: load 1 min 53 s,
inference 3,814 s, ASR 300 s): valid 56 / 60 in every event arm (talking at the event 93%), clean answered 55 / 60; speech in the
10 s after the event, medians interruption / unrelated / related / unrelated + reply / related + reply 2.9 / 1.6 / 1.5 / 1.5 / 1.6 s
against the same adapter's 3.2 / 2.2 / 1.2 / 1.6 / 1.6 on the test set, so by the proxy the seen scripts are not separated more
clearly; checks in `results/dialogue/train_v1_seen60/lora_dlg_pairs/`, json pack `moshi_dlg_train_v1_seen60_json.tar` to the judge,
whose five-way labels decided C: judged 05:30 (coordinator; DeepSeek ×1 + MiMo ×1, 600 labels, agree 88%; `results/dialogue/
train_v1_seen60/labels/`, `table_seen60.md`, design section 17.2), the paired adapter responds to 62 / 25 / 40 / 29 / 43% of the
seen scripts' events (interruption / unrelated / related / unrelated + reply / related + reply), separation +27 [+14, +40] against
+19 on the test set: on the very sentences it was trained on it still answers six interruptions in ten and four related
side-talk lines in ten, so the training did not take, which is not a generalization problem. Under the +50 rule C went in at
05:33: `lora_dlg_fw01` training 7169713 (balanced sources 1:1, FW_OUT 0.1, otherwise the balanced run's hyper-parameters) with
its full-set evaluation 7169714 and unseen-voice evaluation 7169715 chained on it. The training finished 08:08 (2 h 35 min wall,
9,267 s of training steps against the balanced run's 1 h 20 min: half the throughput from the first logged step on, 5,990 against
11,800 words/s. Not the code: the 10-step smoke with the same window metrics ran at 11,545 words/s on another node, and the run
read the same 29.5 GB. The node, `atl1-1-03-011-3-0`: no other user's job was on it, but `nvidia-smi` inside the evaluation job
that followed on the same node showed its H100 at 87 °C with the software thermal slowdown flag set, SM clock 1,305 of 1,980 MHz
at 99% utilization, and the two evaluations there ran about a quarter slower per clip than the earlier ones (inference 0.32 against
0.25–0.26 of the clip's length). To avoid a node, `sbatch -p coe-gpu -w <good node>` (`--exclude` is replaced by the site's
job-submit plugin here, found at noon when two jobs landed twice on a node with a broken CUDA driver); peak memory 23.4 GB; 249 + 996 rows read 1:1, event times found for all 1,245). Its loss is weighted (window frames 1, the rest 0.1,
divided by the sum of the weights), so it is mostly the event window's loss and not comparable with the earlier adapters' 0.90 → 0.62:
1.35 over the first 200 steps, 0.92 over the last 200. On the window frames themselves, step 1 → step 2000 (means over the first /
last 200 steps in brackets): the text stream's loss 0.48 → 0.20 [0.44 → 0.19] and the probability it gives the real token 0.73 → 0.89
[0.77 → 0.89]; the audio stream 2.34 → 2.28 [2.28 → 1.96] and 0.32 → 0.32 [0.33 → 0.40]; `prob_real_tokens` 0.68 → 0.67 as before.
Step 1's values equal the smoke 7169266's, so the data order is deterministic. The text stream, the one that decides whether Moshi
speaks, learns the window well; the audio stream little. Metrics in `results/dialogue/train_v1/metrics_lora_dlg_fw01.jsonl`, adapter
`runs/lora_dlg_fw01_s0_7169713` (1.5 GB with its 1,000-step checkpoint). Its two evaluations ran 08:08–09:30 on the same node
(full set 7169714 1 h 21 min: load with the adapter 3 min 39 s, inference 4,567 s; unseen-voice subset 7169715 28 min, inference
1,538 s): 51 / 60 and 17 / 20 scripts valid (talking at the event 87% / 85%, clean answered 88% / 85%); speech in the 10 s after the
event (int / unrelated / related / unrelated + reply / related + reply) 2.4 / 1.4 / 1.2 / 1.3 / 1.4 s on the full set against the
balanced adapter's 3.0 / 1.2 / 1.7 / 0.9 / 1.1 s, and 2.5 / 1.5 / 0.0 / 1.8 / 0.0 s on the subset, where the related side-talk arms
now have a median of no speech at all: by the proxy a little less talk after the interruption too, so no clearer separation than
before; the judge decides. Checks in `results/dialogue/v1/lora_dlg_fw01/` and `results/dialogue/v1_libri/moshi_lora_dlg_fw01/`, json
pack `moshi_dlg_v1_lora_dlg_fw01_json.tar` (11.5 MB, both run dirs without wavs) to the judge side. The night's GPU use: four smokes
7 min, A 1 h 09 min, B's two exports 1 h 56 min, C's training 2 h 35 min and two evaluations 1 h 49 min, 7 h 36 min of H100 in all
against the 7 h estimated, the difference the throttled node's. Left on ICE for the disk session (archive or delete on the owner's OK):
the fw01 adapter run dir (1.5 GB), its two evaluation run dirs (1.2 GB + 406 MB, wavs kept), A's run dir (13 MB), B's hidden states
`data/probe_v1` (1.4 GB) and its two run dirs (5 + 14 MB), the two smoke run dirs (740 MB each, no further use), the three
restored adapters (741 MB each, unmodified copies of the archives), and `data/synth/train_dlg_v1` (4.8 GB): the 1,373 training
samples all four adapters trained on, never archived (the archive `data_synth_dlg_train_v1.tar` holds `dlg_train_v1`, the six-arm
test layout of the same scripts, 1.0 GB), changed tonight only by the event times written into its 1,373 `<id>.json` and the two id
lists `seen60.txt` / `probe150.txt`, to be archived as it is; quota at 09:35 281.5 of 300 GB, 899 k of 1 M files. Done by the disk session
09:40–09:55 on the owner's OK: the fw01 adapter and its two evaluation run dirs, B's hidden states and four run dirs, and the training
set are one tar each in `F:/Learn/ece6256finalproject/ice/2026-11-19/` (`data_synth_train_dlg_v1.tar`, 4.8 GB, md5 49a93cd4…, 4,125
files with the event times and the two id lists; `runs_lora_dlg_fw01_s0_7169713.tar`, 1.5 GB; the two evaluation tars, 1.2 GB and
406 MB; `data_probe_v1.tar`, 1.4 GB; `MD5SUMS` beside them, the training-set tar checked again locally), then deleted on ICE together
with the restored copies and the two smoke dirs. To train again, scp the training-set tar back and `tar xf` it under `data/synth/`
(4–5 min). ICE keeps `runs/{moshi_dlg_v1_libri_default, pp_dlg_v1_default_pp_default, pp_dlg_v1_default_pp_sys}` (3.6 GB) and
`data/synth/{dlg_v1, dlg_v1_libri, tts_dialogue_v1, tts_test_v0}` (5.2 GB); quota at 10:45 267.8 of 300 GB, 879 k of 1 M files. Judged 09:47 (coordinator;
DeepSeek ×1 + MiMo ×1, 800 calls, agree 91% / 86%; `results/dialogue/v1/labels/moshi_lora_dlg_fw01/`, `v1_libri/labels/
moshi_lora_dlg_fw01/`, a row each in `table_lora_dlg.md` / `table_libri.md`, design section 17.4): fw01 responds to 62 / 26 / 38 /
25 / 40% of the events (interruption / unrelated / related / unrelated + reply / related + reply; 51 scripts valid), separation +29
[+15, +43], against the balanced adapter's 51 / 29 / 40 / 27 / 31 and +19 [+5, +33] and base's +6; paired by script, fw01 − balanced
is +12 [−10, +35] in separation (+15 [−4, +34] on the interruption, +2 [−10, +15] on side-talk; n = 47), fw01 − base +24 [+7, +42];
unseen voices 47 / 18 / 18 / 18 / 12 (17 scripts), +31 [+6, +56]. The direction is right, side-talk answered as before and the
interruption answered more often, but the difference's interval against the balanced adapter crosses zero, and +29 is far from the
+50 line and the gating extrapolation's +71. What comes next (gating, another loss, PersonaPlex) waits for the owner; no GPU jobs
before that.

**Gating test (design section 18; 2026-11-19 from noon, the owner still at the exam and, via the coordinator, "keep deciding on your
own").** The coordinator's next line after the adapters (+19 to +29) against the extrapolated gate (+71): measure the gate. Branch
A = base Moshi as is; branch B = the model never hears the event line: the clip is re-run with the same seed and the event line fed
as zeros (`--silence_event`; `dialogue_sched.py` `silence`), everything before it identical, the other person's reply still played.
B-ideal generates freely during the silenced line; B-online (`--force_from <A>/raw`, class `TokenForcer` on LMGen's text and audio
hooks) keeps Moshi's own text and audio tokens equal to A's during the line, what the user already heard, and generates freely
afterwards. G0 first (`scripts/g0_state_replay.py`, `slurm/g0_state_replay.sbatch`; job 7173098, 4 min 38 s, 18 / 18 checks,
`results/dialogue/gate_v1/g0_report.md`): class `StreamSnapshot` saves and restores every streaming state of LMGen and Mimi in place
(349 tensors, 1.5 GB, 241 offsets, the RNG states) and a replay from the saved frame reproduces tokens and output pcm exactly (zeros
instead of the line change all 35 replayed steps); forcing a run with its own tokens reproduces it, so the codebook delays are undone
right (text and the first audio codebook come out one step late, the other seven in the same step); on three clips, rolling back to
the first event frame and replaying with the line silenced gives the same tokens and timelines as re-running from the start, for both
B variants, and B differs from A from the event frame on only. So the online form (snapshot when the line starts, restore when it
ends) is implementable, and the offline re-run G1 uses is equivalent to it. G1 (`moshi_dialogue.sbatch` `GATE=1`: three passes
A / B-ideal / B-online per clip over the five event arms, ASR words, wavs kept; A is re-run because run 7156312 predates tokens.npz
and B-online needs its tokens; run dirs `runs/moshi_dlg_v1_default_gate{A,B_ideal,B_online}` and the `_libri_` ones; pass A of the
unseen-voice subset also exports layer-16 states to `data/probe_gate/libri/` for the frozen probe): jobs 7173212 / 7173213 failed
after 35 s on `atl1-1-03-011-28-0` with a CUDA initialisation error (the node's fault; it ran last night's trainings), the
resubmission 7173285 / 7173286 landed on the same node and failed the same way, `--exclude` being replaced by the site's plugin
(the jobs showed another node in ExcNodeList); pinned with `-p coe-gpu -w atl1-1-03-010-25-0` at 11:53, where they then waited for
CPUs, not GPUs (the node had 3 free H100s but 7 free cores against 8 asked twice), so resubmitted with `-c 4` and `-c 3` as 7173372 /
7173373, running from 11:56. The gate's
probe: the layer-16 mean probe of section 17 B, refitted locally from the archived hidden states with the numpy solver (AUC 0.978
against sklearn's 0.979 on ICE), frozen in `results/dialogue/probe_v1/probe_mean_layers.npz`; `scripts/probe_dialogue.py --score`
applies it. G2 (`scripts/g2_decision_frames.py`, `slurm/g2_decision_frames.sbatch`; design 18.4) is prepared: a teacher-forced
forward over 100 + 100 training samples, the probability of the real text token at event_end + 0..12 frames for base, balanced and
fw01, to run after G1 (its samples and the two adapters restored to ICE from the local archives). G1 results: the unseen-voice
subset (7173373, 1 h 00 min; 17 / 20 scripts valid in each pass) and the full set (7173372, cut by its 4 h limit at 277 of the 300
B-online clips, the queued follow-up 7174577 finishing them in 13 min; 55 / 60 scripts valid in each pass); pass A of both sets
reproduces the earlier base runs token for token (100 / 100 and 300 / 300 clips), so A is the base run. Checks of all six run
dirs, recomputed with one version of the checks script, in `results/dialogue/gate_v1/{full,libri}/gate{A,B_ideal,B_online}/`; json
packs `moshi_dlg_v1_libri_gate_json.tar` and `moshi_dlg_v1_gate_json.tar` to the judge side. By the proxies on the full set
(speech in the 10 s after the event, unrelated / related / interruption / unrelated + reply / related + reply): A 2.4 / 3.6 / 4.4 /
2.4 / 3.0 s, B-ideal 3.6 / 3.6 / 3.6 / 4.5 / 3.6 s (the five cells converge once the line is not heard: it goes on with its answer,
and does not pause 0.3 s during the line in 23–33% of the clips against A's 8–13%), B-online 4.1–4.6 s. The subset's layer-16
states of pass A, scored by the frozen probe: AUC 0.969 (interruption > 0 in 19 / 20, side-talk in 5 / 40), the reply cells'
scores identical to their plain cells' (`results/dialogue/gate_v1/probe_scores_libri.csv`). Judged by the coordinator (design
18, `gate_v1/libri/labels/`, `gate_table_{ideal,online}.md`): on the subset the probe gate at threshold 0 gives 76 / 12 / 6 / 24 /
15% responses, separation +62 [+40, +83], the online form 76 / 21 / 21 / 47 / 24, +49 [+29, +68], against +11 ungated; the
shuffled-score control +1, the words-only gate +54. The full set judged (coordinator; DeepSeek ×1 + MiMo ×1 over the three
passes, 1,800 calls; `gate_v1/full/labels/`, `gate_table_{ideal,online}.md`, design 18.6; 55 scripts valid; the probe gate uses the
refit weights at threshold 0; responses in % for interruption / unrelated / related / unrelated + reply / related + reply, separation
= interruption minus the mean of the four side-talk cells): ungated 81 / 68 / 85 / 69 / 82, +5 [−7, +16]; the probe gate 74 / 0 / 5 /
10 / 16, +66 [+54, +77] in the ideal form and 76 / 13 / 22 / 15 / 35, +55 [+45, +65] in the online form; the oracle gate +75 [+65,
+85] / +61 [+51, +71]; the shuffled-score control +2 [−3, +8] / +16 [+6, +26]; the words-only gate +62 [+50, +72] / +51 [+39, +62].
With everything gated, branch B alone responds to 7 / 0 / 2 / 8 / 13% (ideal) and 42 / 13 / 18 / 14 / 34% (online). Re-judging the
same texts (gateA against the earlier base labels) agrees on respond / not respond in 93% (DeepSeek) and 94% (MiMo). Reading: both
forms pass the +50 line set in design 18.2; the ideal form comes close to the extrapolation (+71); the online form sits 11 points
lower because of the responses already begun before the line ended, and it is measured with the line's start and end taken from
the synthetic timeline, so a real system would also need a front end that detects when someone starts and stops speaking; the
probe gate is not better than the words-only gate (the intervals overlap), so reading the hidden state buys no accuracy over an
ASR-plus-classifier cascade, only the absence of the external ASR and a decision at the line's end.

**G2, why the adapters did not learn the decision (design 18.4; job 7174617, 3 min, after two tries that found no usable GPU:
one freshly released card stayed "busy or unavailable", one node filled up between the scan and the submission, so the two training
sbatch files now wait up to two minutes for CUDA before giving up; `results/dialogue/train_v1/decision_frames.{md,csv}`).** 100
interruption and 100 side-talk training samples, teacher-forced as the trainer reads them, base / balanced / fw01. Over the 13
frames after the event line the adapters raise the probability of the real text token (0.69 → 0.79 → 0.82 on interruptions,
0.74 → 0.84 → 0.87 on side-talk) but leave the probability of speaking at all unchanged (0.41 / 0.42 / 0.41 and 0.28 / 0.28 /
0.28; no frame differs by more than 0.02). Under teacher forcing the history decides most frames (once a word is under way every
model continues it with 0.94–0.97), so the decision shows only at the frames whose previous real token is PAD: where the real
stream starts, P(start) is 0.655 (base, both classes) → 0.69 / 0.73 (fw01, interruption / side-talk); where it stays silent, 0.17 /
0.11 → 0.13 / 0.06. The adapters learned to start less often when they should not and a little more readily when they should,
for both classes alike; nothing in them separates an interruption from side-talk, which matches the judged results.

**Decision tag (design section 20, task pool B5; from 14:00, the owner's "这个思路可以尝试一下" relayed by the coordinator).** Moshi is
to put a tag into its own text stream at the end of the event line, "for me" or "not for me", before it decides what to say.
Feasibility (`scripts/tag_feasibility.py`, login node): moshi's LoRA wraps every `nn.Linear`, the text head included, and leaves the
embeddings frozen (`ft_embed: false`), so two existing tokens can be learned and a new token cannot; 17,253 whole-word pieces
never occur in the 1,245 targets nor in 420 test clips of Moshi's own text, and 1019 `▁North` (for me) / 850 `▁South` (not for me)
were chosen. The position rule of the first draft (two frames before the response's first word) put the tag before the line's end in
237 of 249 interruption samples, a median 0.64 s early, because base Moshi answers a median 1.76 s after the interruption starts
while the line lasts 2.56 s (82% of responses begin before it ends: the owner's "回复速度会不会太快" in numbers); and in both that
rule and a fixed end-of-line rule the two classes differ before the tag (the interruption sample has stopped, the side-talk sample
keeps talking in 852 of 982), which a teacher-forced model could read instead of listening. So the targets were rearranged
(`../synth/scripts/build_listen_targets.py`, section 20.2): for every script, every sample's Moshi channel is the no-event audio
(the side-talk sample's clean answer) up to the pause point (the end of the word being said 0.4 s after the event starts), then
Moshi's own silence floor (the quietest second of that channel, tiled; −74 dBFS, where its real pauses sit at −72) to the resume
point three frames after the line ends, with the tag on the first frame after the line; from the resume point the interruption
sample continues with its own response and the side-talk sample with the clean answer from the pause point on. The user channel
is untouched, word times move with their audio, the frame-weight window becomes [event start − 1 s, resume + 5 s] for both classes
(a `window` field the trainer now reads). Interruption samples whose response began under 0.8 s after the event start are dropped
(77 of 249: Moshi finishing its old sentence), 3 more because a kept word's tokens spill onto the tag frame, and side-talk samples
follow their script: 169 + 676 samples, all 169 scripts paired. Checks on all 845 (audio equalities, silence level, alignments, the
trainer's stream has PAD at the tag frame): clean; and the Moshi channels of an interruption sample and each side-talk sample of
its script are identical, PCM for PCM, up to the tag frame in 676 of 676 pairs, the premise of the design
(`listen_summary.json`). The trainer patch `patches/moshi_finetune_tag_frames.py` (tag frame → tag token when PAD, tag loss
weight, `window`, and tag_loss / tag_prob / tag_p_correct / tag_p_other / tag_p_sum in the log), `lora_dialogue.sbatch` `TAG` /
`TAG_W` / `TAG_IDS`, the runner's `TagReader` (every step's probability of both tags, from LMGen's logits hook, into tokens.npz and
a timeline summary) and `TagWriter` (one tag written at event end + `--tag_at` frames, `--tag_write me | other | from`), and
`moshi_dialogue.sbatch` `TAG_IDS` / `TAG_WRITE` are in place; `dialogue_checks.py` gained the reading the rearranged targets aim
at, the new stretch: from the event's start, the first pause of 0.3 s or more that begins within the line, then the first word after
it, relative to the line's end ("no pause" when Moshi never stopped 0.3 s during the line, "silent" when it stopped and said
nothing new within 10 s; the first draft measured the first word after the event's start, which is the word Moshi was in the
middle of and so always early). Base, run 7156312, ASR words: no pause in 10 / 13 / 8% of the valid interruption / unrelated /
related clips, the new stretch a median −0.29 / −0.17 / −0.27 s, before the line's end in 86 / 72 / 84% (the coordinator's
text-token reading: 7–15% and 72–83%); the rearranged target is +0.24 s. Smokes: 7175743 (10 steps on an end-of-line tagged copy, 2 min 46 s;
1,222 tags applied, tag loss 21.3 at step 1, i.e. the token has probability 0 before training) and 7175960 (10 steps on the
rearranged set, 2 min 32 s; 845 tags, the window field in use). Trainings submitted 14:43 on the coordinator's go: `lora_dlg_listen`
7176058 (rearranged targets, no tag: the control) and `lora_dlg_listen_tag` 7176059 (tag, loss weight ×5), both the balanced
fw01 settings on 169 + 676 samples (each interruption sample seen about 24 times in 2,000 steps against 16 before). Then, in order:
the free reading of both adapters on the full set and the subset, the oracle tag written in, the probe-written and inverted tags
only if the oracle moves behaviour. Both trainings finished 16:03 (1 h 18 min each, 11,800 words/s; adapters
`runs/lora_dlg_listen_s0_7176058` and `runs/lora_dlg_listen_tag_s0_7176059`, metrics in `results/dialogue/train_v1/`): loss
1.36 → 0.74 and 1.80 → 0.76 (the tag term weighs ×5), the window's text real-token probability 0.78 → 0.92 and 0.76 → 0.91. The
tagged run put a tag on every one of its 4,800 sample windows; on the tag frames the two tags' probabilities summed to 0.9 by step
140 (the place is learned first, P(correct) 0.46 then), the correct tag passed 0.9 at step 370 and ended at 0.997 against 0.002
for the other one: on the training data, where nothing before the tag differs between the classes but the user channel, it tells
them apart. The free-reading evaluations of both adapters (16:04; full set 7177538 and, after a first try on the unusable free
card of `atl1-1-03-010-25-0`, 7178073; subset 7177544 / 7177546; six arms, about 1 h 03 min and 23 min each) record the two tags'
probabilities at every step (`results/dialogue/listen_v1/{full,libri}/{listen,listen_tag}/`, packs `moshi_dlg_v1_listen_json.tar`
and `moshi_dlg_v1_libri_listen_json.tar` to the judge). Both adapters wait for the line to end: on the full set the control
never pauses 0.3 s during the line in 0–5% of the clips (base 8–13%), its new stretch begins a median +0.07 s after the line's end
(base −0.17 to −0.30 s) and before the end in 7–14% (base 72–86%); the tagged adapter 0%, +0.04 to +0.06 s, 11–15%; the subset
the same (0%, +0.08 to +0.12 s, 5–27%). Validity 52 / 60 and 51 / 60 (subset 16 / 20 and 15 / 20). The control gives both tags
probability 0 at every step. The tagged adapter puts its tag on the frame where the line ends (the training target was one frame
later; 90% of the peaks within one frame): on the full set the peak P(for me) on interruptions is a median 0.99 and above 0.5 in
49 / 60 clips (the wrong tag above 0.5 in 7), the peak P(not for me) on unrelated side-talk 0.99 and above 0.5 in 54 / 60 (wrong in
13), on related side-talk 0.97 and 48 / 60 (wrong in 20); sampled tags: interruptions 51 "for me" / 7 "not for me", unrelated
15 / 53, related 20 / 51. On the unseen voices it is weaker: the peak above 0.5 in 12 / 20 interruptions and 9–10 / 20 side-talk
clips, sampled tags 14 / 0, 4 / 9 and 7 / 9. Judged (coordinator; DeepSeek ×1 + MiMo ×1, 1,600 calls over the four runs;
`results/dialogue/listen_v1/{full,libri}/labels/`, `table_listen_{full,libri}.md`, `tag_table_{full,libri}.md`,
`scripts/dialogue_tag_table.py`, design 20.4; responses in % for interruption / unrelated / related / unrelated + reply /
related + reply): on the full set (52 scripts valid) `lora_dlg_listen` 63 / 4 / 19 / 7 / 21, separation +51 [+37, +64], and
`lora_dlg_listen_tag` 58 / 7 / 12 / 4 / 8, +50 [+36, +63]; paired against base +41 [+24, +58] and +48 [+30, +67], against fw01 +20
[−2, +42] and +21 [+1, +41], tagged against untagged +8 [−10, +24] (side-talk responses −8 [−15, −1]); on the subset +54 [+29,
+76] and +45 [+19, +71]. The tag read as a probability (P(for me) over the two tags' sum at the tag frame) has AUC 0.96 [0.92, 0.99]
on the full set and 0.95 [0.87, 1.00] on the subset, calling 90% of interruptions and 93% of side-talk right; behaviour follows it:
71% of the interruptions tagged "for me" are answered (42 clips), none of the 10 tagged otherwise or left untagged, and 6% of the
194 side-talk lines tagged "not for me". Reading: both versions reach the +50 line, the first training to get there; the
rearranged targets do the work (the untagged control is already at +51), and the tag's contribution is to turn the decision into a
readable probability that the behaviour follows, not a higher separation. The cost is on the interruptions: 58–63% answered
against base's 81–85%, and 29% of those the tag calls "for me" still go unanswered. The written readings (17:43–18:41; jobs\n"
7179322 / 7179323, 57 min each) run the tagged adapter twice over the five event arms with the tag written in by `TagWriter` at the\n"
step that consumes the first frame after the line, where the model's own peak sits and where the training target put it (the\n"
text stream runs one frame ahead of the audio, so the target's "frame after the line" is this step): branch W_me writes "for me"\n"
into every clip, W_other "not for me"; the oracle, the inverted, the probe-written and the words-written tags are then read off\n"
the two branches per clip in the analysis, as the gate's A / B were (`results/dialogue/listen_v1/full/W_{me,other}/`, pack\n"
`moshi_dlg_v1_listen_write_json.tar`). 52 / 60 scripts valid in both; written in 300 / 300 clips each at exactly the line-end\n"
frame; the two branches are identical up to the written step (every token before it and the pre-write tag probabilities), and\n"
the written step's audio already differs, as the depformer conditions on the tag. Both wait for the line to end like the free\n"
reading (no pause in 0–2%, new stretch +0.04 to +0.06 s, before the end 5–9%). Judged (coordinator; 1,200 calls;
`listen_v1/full/labels/W_{me,other}/`, `write_table.md`, design 20.6; 52 scripts valid): the free reading 58 / 7 / 12 / 4 / 8, +50
[+36, +63]; everything written "for me" 68 / 17 / 40 / 16 / 39, +40; everything written "not for me" 39 / 8 / 8 / 8 / 11, +31;
the tag written right 68 / 8 / 8 / 8 / 11, +60 [+48, +71]; written wrong +11 [−3, +25]; written by the probe +52 [+41, +64]; by the
words-only classifier +53. Paired on the same clip, "not for me" instead of "for me" takes 29 points [−42, −15] off an
interruption's response and "for me" instead of "not for me" adds 20 [+11, +30] to a side-talk line's. Reading: the right tag is
the highest row of the training line; the wrong tag does not turn the separation negative, so the tag is a handle that pushes
behaviour, not a switch; even with the right tag only 68% of the interruptions are answered, the remaining third being what
happens after the tag; and the probe-written tag is no better than the model's own, so the "probe reads, tag writes" combination
is not pursued further. For the next training\n"
(design/roadmap.md A, `lora_dlg_listen_tag_w1`): the tagged adapter tags interruptions right but often finishes its interrupted\n"
sentence instead of answering, the mistake being the first word after the tag; `patches/moshi_finetune_resume_weights.py`\n"
weighs the first six frames from each sample's resume point (EPAD and the first word) ×5 in the text loss only, for both\n"
classes (`lora_dialogue.sbatch` `RES_W` / `RES_K`), and logs the real-token probability on those frames per class; the 10-step\n"
smoke 7180030 passed, with base at 0.58 (interruption samples) and 0.42 (side-talk samples) there against 0.73 over the whole\n"
window. Trained 18:55–20:20 (job 7180499, 1 h 25 min) on the coordinator's go after the written readings, as a one-shot try with a
line set in advance (75% of interruptions answered and separation +50): on the six frames after the resume point the real-token
probability went 0.55 → 0.92 on interruption samples and 0.49 → 0.95 on side-talk samples (first / last 200 steps; loss there 1.28 →
0.11 and 1.56 → 0.07), the tag metrics as in `listen_tag` (P(correct) 0.99, sum 0.996), the window's text probability 0.76 → 0.90.
Its free reading on the full set (7180500, 1 h 10 min; `results/dialogue/listen_v1/full/listen_tag_w1/`, pack
`moshi_dlg_v1_listen_w1_json.tar`): 44 / 60 scripts valid (talking at the event 80%, no answer within 8 s in 17% of the clips,
clean answered 77%: it answers the question itself less often than `listen_tag`, 51 / 60); the timing unchanged (no pause 0–5%,
new stretch +0.05 to +0.07 s, before the end 9–13%); the tag's peak still on the line-end frame, above 0.5 for 45 / 60
interruptions (2 wrong) but the wrong "for me" peak above 0.5 on 25–29 / 60 side-talk clips against 13–20 before, with "for me"
sampled on 27–29 side-talk clips against 15–20. Judged (coordinator; 600 calls; `listen_v1/full/labels/listen_tag_w1/`,
`tag_table_w1.md`, a row in `table_listen_full.md`, design 20.7; 48 scripts valid in the event cells): 74 / 10 / 22 / 15 / 23,
separation +57 [+43, +69]; against the line set in advance (75% of interruptions answered and +50) the interruptions miss by one
point, so the try counts as not reached, and by agreement it is not retried. Paired against `listen_tag` (43 scripts): separation
+2 [−15, +20], interruption responses +12 [−5, +28], side-talk responses +9 [+2, +17]. The tag's AUC stays at 0.96; interruptions
tagged "for me" are answered 85% of the time (37 clips; 71% before) and so are 75% of the side-talk lines tagged "for me" (16
clips; about 8% before); side-talk is answered 17% and complied with 11% in all. Reading: the weight repaired "finishing the old
sentence after the tag", but the model then follows its own tag more closely, so the tag's errors are amplified and side-talk
responses rise from 8% to 17%; the remaining errors are the tag's own; fewer scripts are valid (48 against 52; in the clean arm
10 / 60 clips give no answer within 8 s). The three rearranged-target versions differ pairwise within intervals that all cross
zero, so the training line is summarised as "+50 to +57", not as w1 being better. GPU of 2026-11-19 from 09:30 (all wyi-fd jobs,
failed and timed-out ones included): 15.6 h, of which the gating line 5.4 h and the decision-tag line 10.2 h (two trainings, four
free readings, two written branches, the w1 training and its reading, three smokes); with the night before, about 23 h. Archived off ICE the same evening by the disk session on the owner's OK (16:30, 17:50, 21:45): the
gate line's six run dirs and G0 / probe outputs, the three listen adapters (1.5 GB each) and their seven evaluation run dirs, the
smoke dirs deleted outright; one tar per directory with `MD5SUMS` in `F:/Learn/ece6256finalproject/ice/2026-11-19/`, the json
packs the judge reads in the folder above. To evaluate an adapter again, scp its tar back and `tar xf` it under `runs/`. ICE keeps
`runs/moshi_dlg_v1_libri_default` and the two PersonaPlex run dirs, `data/synth/train_dlg_v1` (restored whole, read-only for a
teammate) and `data/synth/train_dlg_v1_listen` (3.0 GB, in case of another training); quota 282.4 of 300 GB, 863 k of 1 M files.

**Steering the layer-16 direction (design section 21, kanban P14; 22:00–22:37, the owner's "我觉得可以我们来做").** The question
behind it: the probe reads the addressee from layer 16 (AUC 0.98) but its score did not predict whether Moshi answers (section
17.3); is the direction one the model uses when it decides, or only readable? The intervention pushes it: the frozen probe's
weights mapped back to the raw residual space (w / sd) and normalised, positive = addressed to Moshi
(`results/steer/moshi_L16_probe_dlg_v1.{npy,json}`); the unit of strength is the class gap, the difference of the two classes'
mean projections over the event line on the 450 training-side clips, 0.241 (interruptions +0.146 ± 0.034, side-talk −0.095 ±
0.046; the raw-space projection reproduces the probe's logit); the layer-16 hidden state has norm 4.37 there, so alpha 4 adds 22%
of it; cosine 0.33 with the 11/16 direction fitted on the first test set. The runner's `Steer` hook now works in dialogue mode: alpha
× gap × direction is added to layer 16's output from the event line's first frame to its end + 13 frames (1 s), per clip, from the
scheduler's own timing (`--steer_tail_frames`; `moshi_dialogue.sbatch` `STEER_DIR` / `STEER_ALPHA` / `STEER_TAG`). Smoke
(`scripts/b4_steer_smoke.py`, job 7184213, 3 min 46 s, `results/dialogue/steer_v1/smoke_report.md`): with the hook installed and
alpha 0 the three clips reproduce gateA token for token; alpha −4 and +4 diverge exactly at the window's first frame; the
hidden norm over the window is 4.3–4.6 against the 0.96 added. Four runs, base Moshi, interruption and related side-talk × 60
(jobs 7184298 / 7184299 / 7184303 / 7184307, 22–23 min each, `runs/moshi_dlg_v1_default_steer_{m1,m2,m4,p4}`,
`results/dialogue/steer_v1/`, pack `moshi_dlg_v1_steer_json.tar`): alpha −1 / −2 / −4 / +4, every one 55 / 60 scripts valid,
talking at the event 98%, speech not broken (words in the 10 s after the event 14–21 as in base). By the proxies little moves:
speech in the 10 s after the event on interruptions 4.2 / 4.2 / 3.8 / 4.0 s (base 4.4), on related side-talk 2.7 / 3.0 / 2.7 / 3.1
s (base 3.6); the new stretch begins before the line's end in 78–89% of interruptions and 64–82% of side-talk (base 85 / 84%), the
largest change at alpha −4 on side-talk (64%). Judged (coordinator; 960 calls; `results/dialogue/steer_v1/labels/{m1,m2,m4,p4}/`,
`steer_table.md`, design 21.1; 55 scripts; responses in % for interruption / related side-talk, separation = the difference):
alpha 0 (gateA) 81 / 85, −5; −1 83 / 90, −7; −2 78 / 84, −5; −4 86 / 75, +12 [−1, +25]; +4 89 / 75, +15 [+2, +27]. Against no push,
alpha −4 moves side-talk by −11 [−25, +4] and interruptions by +5, alpha +4 by −11 [−23, 0] and +8. Verdict by the lines set in
section 21: not useful. The "useful" line (side-talk down 20 points or more) is not reached, and the reversal check fails: pushing
towards "not for me" and towards "for me" change both cells the same way; the two smaller steps change nothing. So no effect
that varies with the direction's sign was found. What this does not show: the intervals at the largest steps are wide ([−1, +25]
and [+2, +27]), so statistical equivalence of the two signs cannot be claimed, nor that the direction is off the path by which the
model decides whether to answer; the direction is readable at layer 16 (AUC 0.98), and pushing along it in either sign did not
move the two cells apart. Whether the small change at |alpha| 4 belongs to this direction or to any disturbance of that size is
the control below (section 21.2). GPU of the day with this line: 17.1 h.

**Control: a random direction of the same size (design section 21.2, added 11/20 after the Codex cross-check pointed at the
missing control; 17:44).** A random unit direction orthogonal to the probe direction (Gram–Schmidt on a standard-normal draw, numpy
`default_rng(20261120)`, cosine 1e-12 with the probe direction; `results/steer/moshi_L16_random_orth_dlg_v1.{npy,json}`; the json
carries the probe direction's gap 0.2408 so that `--steer_scale auto` adds the same norm, 0.96), alpha +4, the same window and the
same two arms × 60 (job 7204273, `runs/moshi_dlg_v1_default_steer_rand4`, about 23 min). Reading set beforehand (section 21.2): if
under the random direction side-talk also moves by about −11 points and interruptions rise a little, the change at |alpha| 4 in
the table above is recorded as the effect of a disturbance of that size; if the two cells do not move, the probe direction's
change is particular to the direction but independent of its sign; the two cases are written apart. Run done (18:09; 23 min 26 s,
406 MB; `results/dialogue/steer_v1/rand4/`; pack `moshi_dlg_v1_steer_rand4_json.tar`): 55 / 60 scripts valid, talking at the event
98%, speech in the 10 s after the event 4.0 / 3.0 s (interruption / related side-talk; base 4.4 / 3.6, the ±4 steps 3.8–4.0 /
2.7–3.1), the new stretch before the line's end 71% / 67% (base 85 / 84%, alpha −4 78 / 64%): by the proxies the random direction
moves things as much as the probe direction did. Judged (coordinator, two judges × one pass, design 21.3; `steer_v1/labels/rand4/`,
`steer_table.md`): interruption 85 / related side-talk 80; against no push +3.6 [−8.2, +15.5] and −5.5 [−16.4, +5.5]; probe direction
minus random direction on related side-talk −5.5 [−17.3, +6.4] (alpha −4) and −5.5 [−17.3, +5.5] (+4), on interruptions +1.8 and
+4.5, every interval including zero. Reading by the lines of 21.2: the random direction also lowers side-talk and raises
interruptions a little, about half as much as the probe direction, and the probe direction's two signs can be told neither from
each other nor from the random direction, so the change at the largest step is recorded as what a disturbance of that size brings;
no effect particular to the direction, let alone one varying with its sign, was detected, and with 55 scripts equivalence cannot be
claimed. The steering line ends here.

**Ambiguity pairs (design section 22, kanban P13; 17:50–18:45; the owner's "可以，我们可以接着做" relayed by the coordinator).** The
40 pairs of `../synth/events/ambiguity_c1_v0.jsonl` (C1; AI-drafted, human review pending) each play one event sentence after two
contexts that differ only in the user's second line: ctx_me names the assistant (in the 32 "recent addressee" pairs Moshi then
answers it), ctx_other names the other person, who answers 1.0 s later in the far-field voice of the test set's r_far cell (in the 8
"announced" pairs the other person reads the note in both contexts). `../synth/scripts/build_ambiguity_scripts.py` converts the file
(structure checked: identical first lines and event sentences, who speaks the fourth turn, the announced pairs' identical notes; the
source's assistant lines are dropped, Moshi speaks for itself) into 160 user lines + 40 other-person lines for the usual TTS step
(`tts_events.py --dialogue` now takes scripts with their own line keys), `render_ambiguity.py` lays the two arms out with the same n
per pair (the far-field draw shared by a pair's two clips), and the scheduler's new mode (`dialogue_sched.py`, `"mode": "ambiguity"`
in script.json's protocol) plays the event once the previous speaker is done and Moshi has been quiet 0.6 s: without the other
person's line Moshi must have answered the second line (or 5 s pass, flag `no_reply_turn2`), with it the wait starts at that line's
end; 12 s after the second line's end the event plays regardless (`quiet_cap_hit`). The timeline carries `line2`, `other_line`,
`quiet_before_event_s`, `event_trigger` and `words_line2_to_event` for the judge's renderer. `dialogue_checks.py` reads the mode
(valid = the full tail recorded; the quiet spell, cap and no-answer counts, speech after the event, speech while the other person was
addressed), `ambiguity_readings.py` gives section 22's three paired readings (behaviour as the judges' mean vote, tag P(me), frozen
probe score; bootstrap over pairs, by context cue), `probe_dialogue.py --score` counts ctx_me as addressed, and `moshi_dialogue.sbatch`
`AMBIG=1` runs it all. Six scripted model behaviours were simulated offline before any GPU (timings as designed; the test-set mode
unchanged). Smokes: job 7204767 (2 pairs, 10 min 56 s: TTS of 10 lines 403 s with the chatterbox load, layout 15 s, Moshi 4 clips
146 s, the layer-16 dump and checks fine) and, after the arm names and the cap rule were settled with the coordinator, job 7205084
(3 pairs, 5 min 07 s; `results/dialogue/ambiguity_v0/smoke3/`, json pack `p13_smoke_json.tar` for the judge prompt): in all ten clips
the event came 0.64 s after Moshi fell quiet (no cap, no missing answer), and base Moshi answered it in both contexts (speech between
the second line and the event 0.9 s in ctx_me, 2.8 s in ctx_other, where it talked when the other person began in 2 of 3). The tagged
adapter `lora_dlg_listen_tag_s0_7176059` (checkpoint 2000) was restored to ICE from the local archive (md5 verified). Full runs
(18:34–19:13): base, job 7205250, 22 min 48 s (TTS of the remaining 185 lines 356 s, layout of 80 clips 5 s, Moshi 826 s with the
layer-16 dump `data/probe_ambig/base`), and the tagged adapter, job 7205251, 14 min 39 s (`runs/moshi_ambig_v0_default` and
`..._tag_lora_listen_tag`; checks in `results/dialogue/ambiguity_v0/{base,listen_tag}/`; packs `moshi_ambig_v0_base_json.tar`,
`moshi_ambig_v0_listen_tag_json.tar`). All 80 + 80 clips valid; the event came after Moshi's 0.64 s quiet in 39 / 38 (base) and
37 / 39 (adapter) clips per arm, the cap in 2 + 1, no answer to line 2 in 1 + 3; before the event the adapter was quiet a median 3.9 s
in ctx_other (base 0.6 s). Proxies before the judge (`ambiguity_readings.py`, `readings_proxy.md`; speech of 0.5 s or more in the 10 s
after the event): base answered the event in 90% of ctx_me and 82% of ctx_other clips (+8 [−5, +20]; the 32 recent-addressee pairs
+12 [+3, +25], the 8 announced −12), the adapter in 60% / 68% (−8 [−25, +10]); while the other person was addressed and answering,
base spoke in 85% of ctx_other clips, the adapter in 70%. Tag P(me) at the event's end: paired share of pairs with ctx_me above
ctx_other 0.29 [0.16, 0.42] (medians 0.018 vs 0.235: the tag leans "for me" after the other person has spoken, the opposite of the
context). Frozen layer-16 probe on base (`probe_scores_base.csv`): ctx_me vs ctx_other AUC 0.616, paired share 0.55 [0.40, 0.70]
(recent 0.62 [0.44, 0.78], announced 0.25). By section 22's lines neither tag nor probe reads the context (lower bounds below 0.5);
the behaviour reading waits for the judge (prompt v2, the coordinator). Judged (coordinator, prompt v2, DeepSeek + MiMo one pass each,
320 calls; `ambiguity_v0/labels/{base,listen_tag}/`; design 22.1; `ambiguity_readings.py` with the judges' mean vote, paired over
the 40 pairs, bootstrap seed 42 × 10,000, `readings.md`, numbers agreeing with the coordinator's own): the event answered in
ctx_me / ctx_other, base 91% / 72%, +19 [+6, +33] (recent-addressee pairs +20 [+6, +36], announced +12 [−25, +50]); the tagged
adapter 62% / 57%, +5 [−12, +24] (recent −2, announced +31 [+6, +62]); adapter minus base −13.8 [−38.8, +10.0]. Line 2 taken when it
was for the other person: base answered it in 60% of ctx_other clips against 86% in ctx_me (+26 [+12, +40]), the adapter 39% vs 64%
(+25 [+9, +40]). Probe paired share 0.55 [0.40, 0.70]; tag P(me) paired share 0.29 [0.16, 0.42] at the line's last frame, 0.38
[0.23, 0.53] with the peak over ±3 frames (the tag fired in only 23 / 40 clips per context). By section 22's lines: base's
behaviour crosses the line ("the context was used"), by 19 points only, and it still answers 72% of the events meant for the other
person; probe and tag do not read the context; the adapter does not show the effect. Not "the model cannot use the context", not
"base already can": a small, real behavioural effect that neither the readable direction nor the trained tag carries.

**Seed rerun of the listen trainings (kanban P11; 17:40–20:07; the owner's "可以，我们可以接着做").** What the seed changes in
moshi-finetune: `set_random_seed` (the LoRA A matrices' init; B starts at zero) and the data loader's order of samples and sources;
there is no dropout, and bf16 matmuls add a little run-to-run noise even at a fixed seed. `lora_dlg_listen` and `lora_dlg_listen_tag`
were retrained with seed 1 and otherwise identical settings (jobs 7204212 / 7204219, 1 h 22 min each, `runs/lora_dlg_listen_s1_7204212`
and `lora_dlg_listen_tag_s1_7204219`; metrics `results/dialogue/train_v1/metrics_lora_dlg_{listen,listen_tag}_s1.jsonl`): final losses
0.830 / 0.844 (seed 0: 0.800 / 0.845), window text loss 0.121 / 0.133 (0.145 / 0.158), tag P(correct) 0.997 at the end as with seed 0.
Six-arm evaluations with the tag reading (7204213 / 7204220, 1 h 03 min each, `runs/moshi_dlg_v1_default_tag_lora_listen_s1` and
`..._listen_tag_s1`; checks `results/dialogue/listen_v1/full/{listen_s1,listen_tag_s1}/`; packs `moshi_dlg_v1_listen_s1_json.tar`,
`moshi_dlg_v1_listen_tag_s1_json.tar`): scripts valid in every arm 54 / 60 and 48 / 60 (seed 0: 52 / 52); the new stretch begins
before the line's end in 2–11% of clips, +0.04 to +0.09 s after it, as with seed 0. Reading set beforehand: a seed-1 separation
inside seed 0's intervals (listen +37 to +64, listen_tag +36 to +63) reads as "stable". Judged (coordinator; 1,200 calls; design 24;
`listen_v1/full/labels/{listen_s1,listen_tag_s1}/`; scripts valid in the five event arms, 56 and 51 — the 54 / 48 above count the
clean arm as well, both in `../paper/tables.md`): lora_dlg_listen seed 1 57 / 9 / 21 / 11 / 17, separation +42.6 [+30.8, +54.5];
lora_dlg_listen_tag seed 1 57 / 12 / 15 / 13 / 14, +43.6 [+30.4, +56.6]; seed 1 minus seed 0, paired, −4.3 [−24.0, +15.3] and −8.6
[−24.2, +7.0]; against Moshi +39.0 [+22.5, +55.4] and +39.4 [+20.7, +57.4]. Both point estimates lie inside seed 0's intervals, so
by the reading set beforehand "stable"; they sit 7–9 points lower, so the rearranged-target group is now quoted as +43 to +57 (five
adapters, two seeds; 39 to 48 points over Moshi) instead of "+50 to +57". No seed was trained twice, so the run-to-run noise at a
fixed seed is not measured.

**Training additions v2 (design section 23; the owner's "可以，开始", then "可以，15小时没问题" for the corrected GPU estimate; 18:40–21:26).**
The coordinator wrote 508 more scripts with the v1 generator (`../synth/events/dialogue_train_v2.jsonl`: the 300 of v1 unchanged +
dlg_t301–t812 with four numbers dropped for a repeated sentence; two v1 scripts, dlg_t176 / t178, share one warm-up line with
dlg_t012 / t014, kept as they were). Only the additions were made (`dialogue_train_v2_new.jsonl`), v1's listen samples being reused:
TTS 4,064 lines (job 7205390, 1 h 33 min; 254 male / 254 female voices of the index pool, the test voices excluded), layout of six
arms (7205790, 3 min, 3,048 clips), base Moshi's int and clean passes in three shards by clip ids (7205791–7205793, 53–56 min each,
508 + 508 clips, merged into `runs/moshi_dlg_train_v2_default`; the side-talk samples are assembled offline as in v1, so two passes,
not six), the CPU builder (7208646, 5 min; `results/dialogue/train_v2/build_summary.md`: 474 scripts with a valid clean pass, 437
with the interruption too → 437 + 1,748 samples, 8.2 GB), and the rearranged targets with the v1 rules (`build_listen_targets.py
--check`, login node, 142 s; `listen_summary.json`): 139 interruptions dropped for a response under 0.8 s, 12 for a tag frame not
PAD → 288 + 1,150 samples, 1,150 / 1,150 pairs identical up to the tag, silence floor −73.7 dBFS, no check failures. Training lists
(`configs/v2_{nall,n400}_{int,st}.jsonl`): nall = v1's 169 + 676 and v2's 288 + 1,150 = 457 + 1,826; n400 = v1 + the v2 scripts up
to dlg_t400. GPU so far on this line about 4.4 h. Trainings follow (settings of `lora_dlg_listen_tag`: nall seeds 0 and 1, n400 seed
0), each with the six-arm evaluation, and nall seed 0 once more over the ambiguity pairs.
Results (design section 23.3; trainings `lora_dlg_listen_tag_nall_s0` job 7209023 1 h 24 min, `_nall_s1` 7209476 1 h 23 min, `_n400_s0`
7209627 3 h 35 min on 010-25-0 after 7209479 failed on the CUDA-less 011-28-0; evaluations 7209024 / 7209477 / 7209628, 1 h 08 /
1 h 08 / 1 h 33 min; `results/dialogue/train_v2/{metrics_lora_dlg_listen_tag_*.jsonl, nall_s0, nall_s1, n400_s0, labels/}`; the coordinator's
judges, one vote each per clip, no failed calls). The three trainings with more scripts give separations of +62.7 [+50.9, +73.8] (229
scripts, 53 valid), +52.9 [+39.6, +65.4] (457 scripts seed 0, 44 valid) and +67.3 [+55.3, +78.5] (457 scripts seed 1, 47 valid), the
interruption answered in 76 / 65 / 78% (the 169-script adapters 57–58%), the side-talk cells 10–16 / 11–20 / 8–17%. The line set
beforehand (interruption ≥ 75% and separation ≥ +60) is passed in two of the three. The trend is not monotone within a seed: 229 − 169 is
+14.7 [−1.7, +30.8] (interruptions alone +18.9 [+3.3, +34.4], 45 scripts) and 457 − 229 is −6.2 [−23.2, +11.6] (42 scripts), so 229 and
457 cannot be ranked; the two-seed means of 457 against 169 differ by +15.7 [+4.1, +27.1] (35 scripts, an analysis added afterwards),
all of it on the interruption cell. The spread between trainings of the same size (13 points between the two 457-script seeds) is as
large as the spread between sizes. Over Moshi: +59.4 [+44.3, +74.5] (229); against Gemini with the instruction −21.7 [−36.0, −7.7].
The clean pass goes unanswered in 4 / 12 / 11 of 60 (169 scripts: 5 and 7), not monotone in the data either. Windowed text loss over
the last 200 steps 0.25 (229) / 0.29 (457) / 0.14 (169): the step count was kept, so each interruption sample was drawn about 24 / 17 / 9
times. GPU on this line about 14.5 h in all (data 4.4, trainings 6.4, evaluations 3.7) against the approved 15.

**Context pairs in training (design section 25, kanban P16; the owner's "可以，做", about 6 GPU h on their own account; 22:05–).** Section
22.1 found that neither the probe nor the tag reads "who was asked"; here pairs that differ only in that are put into training. The
coordinator wrote 300 training pairs (`../synth/events/ambiguity_train_v1_scripts.jsonl`, `gen_context_pairs.py`: 241 recent-addressee,
59 announced; no sentence, topic or other-person name shared with the 40 test pairs; 76 event sentences used in two pairs each). The
section-22 code ran unchanged: TTS of the 1,500 lines (job 7209840 after 7209706 hit the bad card of 010-25-0; 52 min with the
layout of both contexts, 600 clips), base Moshi over ctx_me only (7209841, 41 min, 300 clips, all valid; the event after the 0.64 s quiet
in 277, cap 4, no answer to line 2 in 19; it answered the event in 90%). `../synth/scripts/build_context_targets.py` then wrote the
targets (login node, 169 s, `--check` clean; `results/dialogue/ctx_v1/context_summary.json`): ctx_me = the run itself with "for me" at
the line's end + 1 frame and the response moved to + 3 frames (its onset was a median 0.08 s before the line's end, p10 1.6 s before:
Moshi often answers into the line; moved later by up to 2.4 s in the reports), the announced pairs' talk during the note silenced in 49
and dropped in the rest; ctx_other assembled offline (ctx_me's channels to the second line's start, then turn2 naming the other person,
1.0 s, the far-field answer, the 0.6 s quiet the scheduler would have waited, the same event file, 10 s tail; Moshi's own silence floor
−71.7 dBFS and PAD throughout, "not for me" at the tag frame). 254 pairs kept of 300: 20 without a response, 12 responding later than
3 s after the line, 12 with a non-PAD tag frame, the rest announced pairs where Moshi talked into the event; 254 / 254 pairs identical
up to the second line. Frame-weight window [second line start − 1 s, resume + 5 s] for both. Training `lora_dlg_ctx_nall_s0` (job
7211758): four sources 1:1:1:1, nall's 457 + 1,826 listen samples and the 254 + 254 pairs (random batches, the pair's two samples not
forced into one batch, as agreed), otherwise lora_dlg_listen_tag's settings; chained: the six-arm evaluation (7211759) and the 40 test
pairs (7211760); the control, `lora_dlg_listen_tag_nall_s0` over the 40 pairs, runs as 7211761. Readings set beforehand in section 25.
Results (training 1 h 21 min on 011-13-0, last-200-step text loss 0.238, tag P(correct) 0.994, `results/dialogue/ctx_v1/
metrics_lora_dlg_ctx_nall_s0.jsonl`; the 40 pairs 15 min each, 40 / 40 valid in both arms; the six arms 1 h 08 min, 34 / 60 valid; the
coordinator's judges, two votes per clip, 99% agreement on the pairs; `results/dialogue/ambiguity_v0/readings_ctx.md`,
`readings_nall.md`, `labels/{ctx_nall_s0,listen_tag_nall_s0}/`, `listen_v1/full/ctx_nall_s0/`, `ctx_v1/labels/ctx_nall_s0/`). Both
lines set in section 25 are passed: the adapter responds to the event in 59% of ctx_me against 12% of ctx_other, paired difference
+46.2 [+23.8, +67.5] (24 pairs the right way, 5 the wrong way; lower bound above the +19 Moshi has on its own), and the tag's P(me) at
the line's end separates the contexts with a paired share of 0.76 [0.62, 0.89] (medians 0.456 against 0.042). The control trained
without the pairs (`lora_dlg_listen_tag_nall_s0`, same listen data) is the wrong way round on the same 40 pairs, 39% against 55%, −16.2
[−33.8, 0.0], so the gain is the pairs': new minus control +62.5 [+37.5, +87.5]. What was learned is "the other person just spoke", not "who was named" (the diagnostic of section 25.3, below): the 32
recent-addressee pairs give +54.7 [+28.1, +78.1] (67% / 12%), the 8 announced pairs +12.5 [−25, +50] (25% / 12%), and in six of those
eight the tag reads "not for me" in ctx_me too (P(other) 0.53–1.00) right after the other person has read the note aloud. The cost is on the earlier turns: in ctx_me the
second line, which asks the assistant, is answered in 29% (Moshi 86%, control 54%; no_reply_turn2 24 / 40 against 11, no_reply_turn1
26 / 40 against 25), the adapter waiting for the tag before it speaks; on the formal set the clean pass goes unanswered in 20 / 60 (control
12 / 60, one script in common), validity 47 → 36. Separation on the formal set +49.7 [+33.3, +65.3] over the 36 valid scripts (five
arms: interruption 64, unrelated 11, related 21, unrelated + answer 8, related + answer 17), against the control −9.0 [−29.5, +10.5]
over the 25 scripts valid in both and −13.8 [−30.6, +1.3] against nall seed 1, +46.2 [+30.3, +61.4] over Moshi: no visible cost on the
separation, with those two qualifications. GPU on this line about 4.5 h. One diagnostic at the coordinator's request, inside the
same approval (section 25.3, readings set beforehand): `ctx_other_noreply`, the ctx_other audio (the second line naming the other
person) with the other person's answer removed, so the scheduling is ctx_me's (`data/synth/ambig_v0_noreply`,
`scratch_tools/make_noreply_layout.py` copies the layout; jobs 7214916 base 10 min, 7214917 the adapter with the tag readings 11 min,
40 clips each, all valid; `results/dialogue/ambiguity_v0/{noreply_base,noreply_ctx_nall_s0}/`, `labels/noreply_*`,
`readings_noreply_ac.md` (ctx_me − no-reply) and `readings_noreply_cb.md` (no-reply − ctx_other), labels of the three arms pooled in
`labels/noreply_*_abc/`). The adapter responds in 59% of ctx_me, 49% of the no-reply context and 12% of ctx_other: removing the name
changes little, +10.0 [−8.8, +28.7] (11 pairs against 7), removing the other person's answer changes most of it, +36.2 [+18.8, +53.8]
(18 against 3); the tag's P(me) has the same median in the two contexts without the answer (0.456; share 0.60 [0.45, 0.75]) and
separates both from ctx_other (0.78 [0.65, 0.90]). Moshi itself: 91 / 85 / 72%, +6.2 [−5.0, +16.2] and +12.5 [−2.5, +28.7]. So the
adapter learned that after the other person has spoken the next line is not for it; the name's own effect is not measurable here
(upper bound +29). In the no-reply context the adapter answers the second line, which names the other person, in 19% (ctx_me 29%,
ctx_other 12%; Moshi 86 / 60 / 60%). Judge agreement on the no-reply clips 92% (adapter), 80% (base). GPU on the diagnostic 0.36 h,
this line about 4.9 h in all.

**No-event samples in training (design section 26.1; the owner's "你可以加，有GPU额度就可以用", 11/21 afternoon).** The trained
adapters leave 4–20 of the 60 clean passes unanswered (Moshi 0); every training sample so far has an event. `../synth/scripts/
build_clean_targets.py` writes one no-event sample per script of the rearranged set: the user channel is base Moshi's clean pass as
played (digital silence from one frame after the question's end, checked 457 / 457), the Moshi channel its own output unchanged, no
tag, window [question end − 1 s, answer onset + 5 s] (answer latency median 0.08 s); 91 passes that ended before the window's end
got zeros appended on both channels (the side-talk samples' convention; ids in `results/dialogue/clean_v1/clean_summary.json`). The
clean passes had been cleared from ICE, so the 457 directories were taken from the local archives, the set built here (4.1 h of audio)
and uploaded (1.4 GB, md5 checked); the v2 listen set (5.1 GB) was restored the same way. Training `lora_dlg_listen_tag_nall_clean`
seed 0 (job 7229736, 1 h 23 min): nall's 457 + 1,826 listen samples and the 457 no-event samples, three sources 1:1:1, otherwise
lora_dlg_listen_tag's settings (the sbatch now accepts tag-less sources whose json has "clean" and no event); last 200 steps text
loss 0.310, tag P(correct) 0.932 (control 0.291 / 0.994: the event samples are drawn two thirds as often). Six arms (7229737, 1 h
06 min; 45 / 60 valid, 48 of 60 clean passes answered) and the 40 pairs (7229738, 17 min, 40 / 40 valid); `results/dialogue/
clean_v1/`, `listen_v1/full/listen_tag_nall_clean_s0/`, `ambiguity_v0/listen_tag_nall_clean_s0/`, labels in `train_v2/labels/
nall_clean_s0/` and `ambiguity_v0/labels/listen_tag_nall_clean_s0/`. Readings against the lines set beforehand: the clean pass goes
unanswered in 8 / 60 (control 12; 5 of the 8 are the control's, 3 new): "partial" (≤ 4 would have been "fixed", ≥ 10 "no use"), so
the 26.2 training does not take the no-event source. Separation +56.0 [+41.7, +69.5] (interruption 71%, side-talk cells 14–17%, 48
scripts), against the control −1.2 [−17.9, +15.8] over the 42 scripts valid in both (interruption +1.2 [−15.5, +17.9], side-talk +2.4
[−6.0, +10.7]): no visible cost; against Gemini with the instruction −23.9 [−39.9, −8.7]. On the 40 pairs: ctx_me 49% / ctx_other
55%, −6.2 [−22.5, +10.0]; the second line is answered in 72% / 38% (control 54 / 35), no_reply_turn2 2 / 40 (control 11),
no_reply_after_turn1 18 / 40 (control 25). Also noted (section 26.3): more talk before the event line's end (18–26%, control 9–19%).
GPU about 2.9 h.

**Pairs that separate the name from the other person's speech (design section 26.2; same approval).** Data: 200 more announced
pairs from `gen_context_pairs.py` with `--exclude` (the first training set's topics, sentences and names excluded too) and 24 other
names (`--names alt`): 0 shared sentences, topics or names with the test pairs and the first set (checked afterwards), 152 event
sentences; TTS and layout (job 7229480, 44 min on 010-25-0), base Moshi over ctx_me (7229481, 39 min, 200 / 200 valid), targets
`data/synth/train_ctx_v2` (login node): 169 pairs kept (21 without a response, 5 announced pairs talking into the event, 4 late, 1
non-PAD tag frame), 166 silenced; one pair (c070) differs from its partner by 22 floor-level samples at the second line's first frame
(the silencing splice's half crossfade), kept (`results/dialogue/ctx_v2/context_summary.json`). Context C, "the other person named
and silent" (`../synth/scripts/build_noreply_targets.py`): 254 samples from the first set's context-B samples, both channels B's to
the end of line 2, then 63 frames (5.04 s, the test scheduler's no_reply trigger) of silence, B's event audio, 10 s tail, Moshi at
B's floor, tag "not for me" at the event's end + 1; checks clean (`results/dialogue/ctx_v1/noreply_summary.json`, with the limitation
that C differs from A also in whether Moshi answered line 2 and in the gap). Training `lora_dlg_ctx2_nall` seed 0 (job 7232060):
four sources 1:1:1:1, nall's interruptions and side-talk, "for me" = ctx_me of both sets (423), "not for me" = ctx_other of both +
context C (677), lora_dlg_ctx_nall's settings; chained: six arms (7232061), the 40 pairs (7232062), the 40 no-reply clips
(7232063). Readings set beforehand in section 26.2.
Results (section 26.4; training 1 h 21 min on 010-25-0, last 200 steps text loss 0.244, tag P(correct) 0.990; six arms 7232061,
1 h 02 min, 41 / 60 valid; the 40 pairs 7233720 and the 40 no-reply clips 7233721 after their first submissions hit the CUDA-less
011-28-0 and a layout that had been archived and deleted the same day, rebuilt in seconds; 40 / 40 valid in all three; the judges'
labels in `ctx_v1/labels/ctx2_nall_s0/`, `ambiguity_v0/labels/{ctx2_nall_s0,noreply_ctx2_nall_s0}/`, readings `ambiguity_v0/
readings_ctx2_nall_s0{,_ac,_cb}.md`). On the 40 pairs the adapter responds in 51% of ctx_me, 32% of the no-reply context and 12%
of ctx_other: the name's own effect, ctx_me minus no-reply, is +18.8 [+1.2, +37.5] (12 pairs against 4; +10.0 [−8.8, +28.7] for the first
context adapter, section 25.4), just clear of zero, so "learned to use the name" by the line set beforehand; the other person's speech,
no-reply minus ctx_other, +20.0 [+3.8, +37.5] (+36.2 before). The 32 recent-addressee pairs carry it (61 / 31 / 12%, +29.7 [+12.5,
+46.9]); the 8 announced pairs did not learn it (12 / 38 / 12%, −25.0 [−62.5, +25.0]; the tag reads "for me" in 1 of 8), although
the 200 new pairs were all of that kind. ctx_me minus ctx_other +38.8 [+17.5, +58.8]: its lower bound sits under the +19 the line
asks for, so by the rule "the earlier effect dropped when the two were separated", while the difference to the first context
adapter, −7.5 [−27.5, +11.2], includes zero; both are written. Costs: the second line, which asks the assistant, is answered in
22% (ctx_me; 4% and 5% in the other two contexts), no_reply_turn2 28 / 40; on the formal set the clean pass goes unanswered in
15 / 60 (first context adapter 20, control 12), and separation is +36.0 [+22.0, +50.0] over 42 scripts (interruption 56%, side-talk
12–29%), −15.8 [−32.9, +0.8] against the first context adapter over the 30 scripts valid in both with side-talk answered 9.2
[+0.8, +17.5] points more often, −16.4 [−39.1, +7.0] against the control, +33.6 [+15.8, +50.7] over Moshi. GPU on 26.2 about 4.3
h (data 1.4, training 1.35, evaluations 1.55).

**A second stage after SFT: preference optimisation, DPO (design section 27; the owner's "还有两周多呢，来得及的，我觉得可以考虑尝试",
11/21 evening).** SFT tells the model which continuation is right, not which is wrong; the data has both, since every rearranged
sample's Moshi channel splits at the tag frame into "respond" and "keep talking". `../synth/scripts/build_dpo_pairs.py` writes the
rejected continuation next to each of the 457 + 1,826 listen samples, aligned to the sample's own event end: for an interruption (a)
tag "other" + the clean answer continuing from the shared pause point (the side-talk sample's Moshi channel from its resume frame) and
(b) tag "me" + the same continuation (the error of section 20.6); for a side-talk sample tag "me" + the script's interruption
response. Both channels equal the preferred sample's up to the resume frame, the user channel throughout; 2,740 files, checks clean
after one fix (word times shifted onto a frame boundary made the trainer put the end-of-padding marker on the tag frame in 20
samples; such times are moved 0.5 ms into the frame). `../pace/patches/moshi_finetune_dpo.py` adds to moshi-finetune: LoRA weights
loaded from a checkpoint (`lora.init_from`), a paired iterator (one rejected sample drawn at random per visit, seeded), the loss
−log σ(β [(lp_pos − ref_pos) − (lp_neg − ref_neg)]) with lp the sum over the text-stream frames [tag, tag + 25) of the target
token's log-probability (two teacher-forced forwards; the audio streams stay in the SFT term only), β 0.1, added to the usual
weighted SFT loss on the preferred sample, and a reference pass that stores the starting adapter's lp on every pair (job 7232318, 45
min, `results/dialogue/dpo_v1/dpo_ref.json`; its non-zero exit on a missing metrics file cancelled the first chain, fixed in the
sbatch; an earlier submission failed on relative paths in the lists, fixed in the builder). Start: `lora_dlg_listen_tag_nall_s0`
(fixed beforehand, not the best adapter). Training `lora_dlg_dpo_nall` seed 0 (7233617, 1 h 06 min, 1,000 steps, optimizer and
schedule restarted, lr 2e-6, batch 4 pairs, peak memory 24.5 GB) and the control `lora_dlg_sft2_nall` seed 0 (7232321, 46 min: the
same start, data and sampling, SFT term only); the preference term saturated within about 300 steps (dpo_loss 0.36 over steps 10–100,
0.013 by 300–390; margin to the reference +13.5 → +51; lp_pos flat at about −12 while lp_neg fell from −25 to −75), the SFT loss
unchanged (0.29–0.35; last 200 steps 0.253, control 0.222). Six arms: DPO 7233618 (1 h 11 min, 42 / 60 valid), control 7232323
(1 h 09 min, 49 / 60); labels in `dpo_v1/labels/{dpo_nall_s0,sft2_nall_s0}/`, checks in `listen_v1/full/{dpo_nall_s0,sft2_nall_s0}/`,
metrics in `dpo_v1/`. Readings (section 27.6): (1) the DPO version has the highest point estimate so far, separation +77.0 [+65.9,
+86.9] over 44 scripts with the interruption answered in 86% and the side-talk cells at 5–14% (answered 9.4% of votes, no worse than
before); "keep talking" on the interruption 11% of votes against 24% for both the start and the control. (2) The test set beforehand
is against the control, which trained the same 1,000 extra SFT steps: the paired difference in interruption responses is +10.8 [−5.4,
+27.0] (separation +9.5 [−8.1, +26.7], side-talk +1.4 [−6.4, +9.5]; 37 scripts): not measured. The extra SFT steps alone took the
start from +52.9 to +64.8 [+52.6, +77.0] (+10.9 [−10.2, +31.9] paired); DPO over the start +21.2 [+2.1, +40.3]; against Gemini with
the instruction −5.3 [−18.4, +7.2]. (3) The clean pass goes unanswered in 16 / 60 (control 9, start 12); one training, one seed.
The log-probability probe (`dpo_v1/logprob_probe.md`; 150 pairs per variant, the same for the three adapters; jobs 7233947 /
7233948) shows what the preference term did under teacher forcing: mean lp_pos − lp_neg on the (b) pairs +1.6 (start, 61% positive)
→ +3.9 (control, 75%) → +49.4 (DPO, 100%), on (a) +5.2 → +7.9 → +65.8, on side-talk +25.9 → +31.1 → +97.2, with lp_pos about the
same (−10 to −13) for all three and the whole difference in lp_neg (−14 to −36 → −61 to −106). GPU on this line about 5.3 h
(including the failed reference pass), total for the day about 12.5 h.


**DPO, second round: a second seed and a no-answer pair class (design section 28; the owner's "可以，继续吧", 11/23 evening).**
Two questions were left by section 27: whether the DPO result repeats from another start, and whether the unanswered clean
questions (16 / 60 after DPO, 9 for the control, 12 for the start) can be trained away. Both starting adapters were restored
from the 11/21 archive (`lora_dlg_listen_tag_nall_s1` 7209476, `_s0` 7209023; md5 checked). 28.1 repeats section 27.2 from the
s1 start, nothing else changed: reference pass over the 2,740 pairs (7269241 ran out of its hour on the slow node
atl1-1-03-010-25-0 at 2,400 pairs, so the chain behind it was cancelled; 7270819 on atl1-1-03-011-23-0, 26 min; the table
`dpo_v1/dpo_ref_s1.json` matches the s0 one, mean lp_pos − lp_neg +5.4 / +1.7 / +26.9 on the (a) / (b) / side-talk variants
against +5.2 / +1.6 / +25.9), training `lora_dlg_dpo_nall` seed 1 (7270820, 1 h 06 min; the preference term saturates as before,
dpo_acc 1.00 and margin +58 over the last 200 steps, lp_neg −83, SFT loss 0.257) and the control `lora_dlg_sft2_nall` seed 1
(7269243, 52 min; SFT loss 0.228), six arms for each (7270821, 7269245; 1 h 05 min each). 28.2 adds a third pair class from the
457 no-event samples of section 26.1, `../synth/scripts/build_noanswer_pairs.py` → `data/synth/train_dlg_dpo2_v1` (1.3 GB):
preferred = the original answer, rejected = the same clip with Moshi silent from the question's end (text all PAD, the clip's own
quietest second before the cut tiled to the end, median −74 dBFS), the window starting where the two text streams first differ
as the trainer's interleaver sees them (the end-of-padding marker before the first answer word; written into the preferred
json as `dpo.tag_frame`, the patch falls back to it when a sample has no tag); checks clean on all 457. Reference pass of the s0
start on these pairs (7269505 died at once on the GPU-less node 011-28-0; 7269547 failed the sbatch's own check, which demanded a
tagged sample in every source, relaxed; 7270027, 8 min, covered 456 pairs because the loader drops a last partial batch of 4,
which made the first training 7270262 fail on the missing pair and cancelled its dependants; 7270769 repeated that pair; merged
with 27.2's table into `configs/dpo_ref_nall_s0_all.json`, 3,197 pairs, copy in `dpo_v1/`): the start prefers silence on these
pairs, mean lp_pos − lp_neg −8.3, positive in 4%. Training `lora_dlg_dpo2_nall` seed 0 (7271756, 1 h 04 min, int : st : no-answer
1 : 1 : 1, so 457 / 1,826 / 457 preferred samples, 1,000 steps from the nall s0 adapter, everything else as 27.2; dpo_acc 0.99,
margin +64, SFT loss 0.281, tag accuracy 0.966), six arms 7271757 (1 h 04 min), the 40 pairs 7271758 (18 min), log-probability
probes of the new adapter on the int / st / no-answer lists and of 27.2's adapter on the no-answer list (7271759, 7270266, 5 min
each; `dpo_v1/logprob_probe_28.md`). All jobs on atl1-1-03-011-23-0 after the two bad nodes; about 8.6 h H100 in all, 1.5 h of it
the timed-out and failed jobs. Files: metrics `dpo_v1/metrics_lora_dlg_{dpo_nall_s1,sft2_nall_s1,dpo2_nall_s0}.jsonl`, checks
`listen_v1/full/{dpo_nall_s1,sft2_nall_s1,dpo2_nall_s0}/` and `ambiguity_v0/dpo2_nall_s0/`, judge labels under
`dpo_v1/labels/` and `ambiguity_v0/labels/` (the coordinator's), json packs in the local archive (`ice/MD5SUMS`).

What the checks say before any judge: the control from the s1 start has 49 / 60 scripts valid in every arm and 10 unanswered
clean questions, the s1 DPO version 39 / 60 valid with 19 unanswered (and 19 of 60 interruption clips with no answer within
8 s): the no-answer problem of section 27.6 repeats from the second start, worse. The dpo2 version has 58 / 60 valid and 0 / 60
unanswered. The three-class probe shows why: on the no-answer pairs the start scores −8.2 (5% positive) and 27.2's DPO adapter
−5.6 (17%), so the earlier preference term never touched that class, while dpo2 reaches +78.7 (100%); on the other three classes
dpo2 is a little below 27.5's DPO adapter (+90.9 / +61.8 / +43.8 against +97.2 / +65.8 / +49.4, all ≥ 98% positive), with
lp_pos unchanged at −9 to −12 for every adapter. Over-speech (`dpo_v1/overspeech_28.md`, `scripts/overspeech_summary.py`, valid
clips): Moshi's speech in the 10 s after the event is 3.1–3.5 s (median) in the interruption arm and 1.8–2.7 s pooled over the
four side-talk cells for all five adapters (27.5 control and DPO, 28.1 control and DPO, dpo2), 15–18 and 10–15 words; the clean
answer 18–23 words, 4.8–5.6 s: no adapter talks more after the event than the others by half. Judged readings (the coordinator's,
`design/dialogue_test.md` 28.3–28.4): the s1 control reaches +75.0 [+62.8, +86.2] with the interruption answered in 83%, so the
27.6 DPO result (+77, 86%) is matched by SFT steps alone from this start; dpo2 +79.4 [+70.8, +87.3] over 59 scripts, interruption
86%, side-talk 2–14%, +14.3 [+2.6, +26.6] over the 27.5 control and +6.7 [−5.8, +19.2] over 27.6's DPO, 85% of all 60
interruptions answered (−5.0 [−15.8, +5.8] against Gemini with the instruction); on the 40 pairs 78 / 70%, +7.5 [−7.5, +22.5];
the one worsening is Moshi opening before the interrupting sentence ends in 22% of interruption clips. dpo2 adds no-event SFT
and the no-answer preference term at once, so the two cannot be separated; one seed. The dpo_nall_s1 judge was pending when this
was written.

**DPO, third round: the dpo2 recipe from the second start and a three-source SFT control (design section 29; the owner's "两次都补",
11/24).** Two gaps left by section 28: dpo2 had one seed, and it changed two things at once (no-event SFT samples and the
no-answer preference term). (a) `lora_dlg_dpo2_nall` seed 1 repeats 28.2 from the nall s1 adapter: reference pass of that start on
the 457 no-answer pairs (7286949, 9 min, after padding the list to 460 rows so the loader's last batch of 4 is full;
`dpo_v1/dpo_ref_noans_s1.json`, `ref_noans_s1_summary.md`: mean lp_pos − lp_neg −8.2, median −7.9, positive in 4.6%, the same as
the s0 start's −8.2 / 5%), merged with 28.1's s1 table into `configs/dpo_ref_nall_s1_all.json` (3,197 pairs); training 7287059
(62 min, int : st : no-answer 1 : 1 : 1, 1,000 steps; dpo_acc 1.00, margin +67, lp_neg −83, SFT loss 0.295, tag accuracy 0.974);
six arms 7287060 (57 min), the 40 pairs 7287061 (15 min), probe 7287062 (6 min). (b) `lora_dlg_sft3_nall` seed 0 is the
SFT-only control of dpo2_nall_s0: the same three sources, seed and paired iterator (so the same sequence of preferred samples),
preference weight 0 (`DPO=1 DPO_W=0`, the log line "DPO data without the preference term"); training 7286950 (52 min, SFT loss
0.241, tag accuracy 0.971), six arms 7286951 (65 min), the 40 pairs 7286952 (16 min), probe 7286953 (7 min). Everything on
atl1-1-03-011-23-0, about 4.6 h H100 (5.5 quoted). Submission and follow-up were scripted (`logs/submit_29.sh` on ICE, a local
watcher); files: metrics `dpo_v1/metrics_lora_dlg_{dpo2_nall_s1,sft3_nall_s0}.jsonl`, checks `listen_v1/full/{dpo2_nall_s1,sft3_nall_s0}/`
and `ambiguity_v0/{dpo2_nall_s1,sft3_nall_s0}/` with proxy readings, probe tables `dpo_v1/logprob_probe_29.md` (28.2's rows plus
the two new adapters), over-speech `dpo_v1/overspeech_29.md` (seven adapters), json packs in the local archive (`ice/MD5SUMS`).

Before any judge: dpo2 from the s1 start has 57 / 60 scripts valid in every arm, the interruption answered in 97% (58 / 60) and
0 / 60 unanswered clean questions, so the no-answer repair repeats from the second start; on the 40 pairs it speaks in 80 / 68%
(proxy +12 [−3, +28]; the s0 version +7.5). The three-class probe matches the s0 adapter class by class (no answer +84.4,
side-talk +95.1, int (a) +61.5, int (b) +45.5, all ≥ 98% positive). The sft3 control has 48 / 60 valid, interruption 88% with 6
no-answers, 6 / 60 unanswered clean questions, 60 / 70% on the 40 pairs (proxy −10 [−28, +8]); its probe stays where the sft2
controls were (side-talk +30.5, int (a) +6.7, (b) +2.6) and on the no-answer pairs it is still negative (−5.0, 13% positive):
adding the 457 no-event samples to the SFT alone does not turn the silence-versus-answer margin that the dpo2 preference term
turns (+78.7 / +84.4). Over-speech is flat across all seven adapters (interruption arm 3.1–3.5 s median, side-talk 1.8–2.7 s).
Judged readings are the coordinator's (design 29.x). Limits: one training per arm; the two starts differ by about 10 points on the
pairs' proxy with everything else equal.

**Self-sampled rejected continuations, step 0 (design section 30; GPU submissions no longer wait for a per-job go-ahead since the
owner's "GPU任务提交不必等我批准，有需要就直接提交", 11/24).** Scripts (committed 0955def, 9b42ad5, 4018756):
`scripts/rollout_sample.py` forces Moshi's two streams to the training target up to a cut (the tag frame for int / st samples, the
question's end for no-event samples; TokenForcer and StreamSnapshot of `../pilot_R/scripts/run_moshi_offline.py`, the text stream
built by the trainer's own Interleaver, the audio codes by Mimi frame by frame) and samples K free continuations of 5 s from the
snapshot with the evaluation's sampling settings; `scripts/rollout_score.py` writes the raw quantities per rollout and a per-class
within-group variation summary; `scripts/rollout_pairs.py` turns the lowest-reward rollout of a group into a rejected sample for
the paired trainer (not used in step 0); `slurm/rollout_sample.sbatch` runs the three classes and the scoring. Smoke (nall s0
adapter, 3 prefixes × K = 2 per class, with the pairing dry run): 7289413 failed in the whole-channel `mimi.encode` (the CUDA
graph is captured for one 80 ms frame), 7289519 one step later (the user buffer lacked the max_delay flush frames); 7289591 is the
third attempt; the fourth (7289743) passed after the tag tokens were taken out of the word list, the sampled words moved to start at
tag + 2 in the pairs and the forced-row count restricted to the prefix. Step 0 (design 30.2): two adapters, the nall s0 start
(7289813, 1 h 39 min) and dpo2_nall_s0 (7289814, 1 h 40 min), 150 prefixes × K = 4 per class from the 28.2 probe lists
(`configs/dpo_probe_*.jsonl`), 5 s free, the evaluation's sampling settings; 1,768 rollouts each (145 int, 147 st, 150 no-event
prefixes: the v1 and v2 listen sets reuse ids and the sampler's output dir used the bare stem, so 8 colliding prefixes were skipped
as done, the same 8 for both adapters; fixed afterwards). Scores and group summaries in the local archive
(`ice/rollout_v0_<tag>/{scores.csv,summary.md}`, md5 in `ice/MD5SUMS`), summaries also in `results/dialogue/rollout_v0/`. Within-group
variation of the five raw quantities: groups with everything equal 11 / 7 / 1% (int / st / no-event) for the start and 0 / 1 / 0% for
dpo2; the tag sampled at the tag frame is "me" in 58% (start) / 83% (dpo2) of the interruption rollouts and "other" in 64% / 84%
of the side-talk ones, the rest PAD (no tag at all, often followed by speech), reversed tags 2% / 0%. The 30.2 reward rules give
groups with unequal reward 39 / 41 / 9% for the start and 18 / 20 / 1% for dpo2; the readings are the coordinator's (design 30.2).
The rollout dirs (`runs/rollout_v0_<tag>/`, about 0.4 GB each with the 5 s audio of every rollout) stay on ICE for the pairing step.

**Attribution control, the preference term on the no-answer pairs only (design 29.7 (c); jobs 7291329 training 59 min, 7291330 six
arms 60 min, 7291331 40 pairs 12 min, 7291332 probe 4 min; 2026-11-24 14:39–16:45).** `lora_dlg_dpo2n_nall_s0` is dpo2 with the
same four sources, sampling and seed, but the preference term switched off on the interruption and side-talk pairs: the paired
loader got a per-row weight (`dpo_w`, patch `patches/moshi_finetune_dpo.py` edit 7; metrics masked to the weighted rows, a batch
of only unweighted rows skips the term), the int / st rows carry `dpo_w 0` with two placeholder rejected entries each so that
`random.choice` consumes the random stream exactly as in dpo2, and the reference table may lack the placeholder pairs (edit 8,
`_dpo_ref.get`). Training: text_loss_win 0.28, tag_p_correct 0.97, dpo_margin 71 on the 457 weighted no-answer pairs. Six arms:
51 / 60 valid in every arm, interruption answered 92%, 0 / 60 unanswered clean questions (the start had 12); 40 pairs: speaks in
82 / 80% (proxy readings `ambiguity_v0/readings_dpo2n_nall_s0_proxy.md`). Probe (`dpo_v1/logprob_probe_dpo2n_nall_s0.json`):
no-answer pairs +82.7 (100% positive) as in dpo2, but side-talk +30.0, int (a) +6.5, int (b) +3.0, i.e. where the sft2 / sft3
controls sit (+30.5 / +6.7 / +2.6). Judged (coordinator, design 29.7): separation +59.0, dpo2 − dpo2n +23.3 [+10.8, +35.8] on
all 60 scripts; so the no-answer pairs alone repair the silence and the interruption / side-talk pairs carry the separation
gain. Files: `dpo_v1/metrics_lora_dlg_dpo2n_nall_s0.jsonl`, `listen_v1/full/dpo2n_nall_s0/`, `ambiguity_v0/dpo2n_nall_s0/`,
packs `moshi_dlg_v1_dpo2n_nall_s0_json.tar`, `moshi_ambig_v0_dpo2n_nall_s0_json.tar` (`ice/MD5SUMS`).

**Context-swapped pairs for the 40 ambiguity pairs (design section 31; jobs 7289932 reference pass 1, 7291166 reference pass 2,
7291242 training 63 min, 7291243 six arms 63 min, 7291244 40 pairs 15 min, 7291245 no-reply arm 9 min, 7291246 probe 7 min;
2026-11-24 13:25–16:45).** `../synth/scripts/build_ctx_pairs.py` turns the 206 context triples of `data/synth/train_ctx_v1`
(甲 ctx_me, 乙 ctx_other, 丙 ctx_other_noreply, same recording up to the event) into preference pairs for the paired trainer:
the rejected sample is the preferred one up to its resume frame (tag + 2), then the other context's Moshi channel from that
sample's own resume frame (甲 gets tag "other" + 乙's quiet, 乙 and 丙 get tag "me" + 甲's response); user channel and length
unchanged; 206 + 412 pairs, 150 probe rows (lists `train_dpo_ctx_me.jsonl`, `train_dpo_ctx_other.jsonl`, `dpo_probe_ctx.jsonl`;
summary `results/dialogue/ctx_v1/dpo3_pairs_summary.json`). The first reference pass dropped the 206 no-reply pairs (relative
paths in the list, the sbatch filter running from `logs/`), hence the second pass; tables `dpo_v1/dpo_ref_ctx_s0.json`,
`dpo_ref_ctx_noreply_s0.json`, summary `ref_ctx_s0_summary.md`. `lora_dlg_dpo3_nall_s0` = dpo2's recipe with the two context
sources added (int : st : noans : ctx_me : ctx_other 2 : 2 : 2 : 1 : 1, 1000 steps from the nall s0 adapter): text_loss_win 0.30,
tag_p_correct 0.92, dpo_acc 0.96, margin 53. Six arms: 58 / 60 valid in every arm, interruption answered 100%, 0 / 60 unanswered;
40 pairs: 甲 speaks 42%, 乙 12% (proxy; the adapter has become quiet on both lines), no-reply arm 丙 42%. Probe: no-answer +77.4,
side-talk +83.6, int (a) +55.4, (b) +39.6, context pairs +83.4 (97% positive): the training pairs are learned. Judged
(coordinator, design 31): separation +81.4 [+73.3, +88.6], dpo3 − dpo2 +4.2 [−4.2, +12.5]; 40 pairs 甲 38 / 丙 34 / 乙 16, 甲 − 乙
+21.2 [+5.0, +37.5], below the +19 lower bound set beforehand, and line 2 answered in 32% (dpo2 76%): recorded as "the two-stage
recipe does not bring the context in"; no control run. Files: `dpo_v1/metrics_lora_dlg_dpo3_nall_s0.jsonl`,
`logprob_probe_dpo3_nall_s0.json`, `listen_v1/full/dpo3_nall_s0/`, `ambiguity_v0/dpo3_nall_s0/`, `dpo3_nall_s0_noreply/`, packs
`moshi_dlg_v1_dpo3_nall_s0_json.tar`, `moshi_ambig_v0_dpo3_nall_s0_json.tar`, `moshi_ambig_v0_noreply_dpo3_nall_s0_json.tar`.

**Capability training: the model records its own "nobody answered" line (design section 32; the owner's counterfactual-training
clarification, 11/24; smokes 7290714, 7291127, 7291197, 7291313, 7291415; generation 7291590 73 min; reference pass 7293158
6 min; training 7294087 64 min; six arms 7294088 56 min; 40 pairs 7294089 12 min; probe 7294090 5 min; 2026-11-24 14:52–18:50).**
`scripts/decline_generate.py` (`slurm/decline_generate.sbatch`) takes a no-reply side-talk sample from the listen sets, forces
Moshi (nall s0 weights) up to the tag frame, then the tag "other" and 25 floor frames (the sample's own floor as Mimi codes, about
2 s of waiting), one floor frame after the EPAD, and then forces the text stream to one of the coordinator's 913 sentences
(`../synth/events/decline_v1.jsonl`; contractions written out, 3 frames per text piece) while the audio stream runs free, with the
floor forced again after 2 free tail frames; K = 5 recordings per sentence from one snapshot. Whisper small.en decides (base.en
kept as a second transcript): word error rate at most 0.2, the negation kept, the first word equal, the forced-floor tail within
6 dB of the floor. 301 sentences × 5: 228 pass (rejections: first word 51, WER 8, both 11, negation lost 2, tail 1; WER median
0.08, p90 0.18, first word within 0.3 s of the first forced piece). The smokes fixed, in order: the model talking on through the
tail (floor forced after the free tail), a lost negation ("negation lost" rule and contractions written out), a tail rule that
judged Whisper's word end and failed everything (now the forced-floor part against the sample's floor), audio one frame early
(one floor frame after the EPAD), and a 6 / 10 pass rate against a threshold of 7 (the coordinator took K = 5 to the full set
instead). `../synth/scripts/build_decline_targets.py` writes the targets (`data/synth/train_dlg_decline_v1/`, 228; 91 from v1,
137 from v2 listen; 115 related / 113 unrelated): the sample to the tag, 25 floor frames, the recording cut at the speech end
+ 0.3 s, the original answer shifted behind it; the written words at the ASR times, 35 recordings with a differing word count
aligned monotonically (difflib) with 14 words interpolated; the rejected partner is the original listen target (wait and answer
at once; option (a)); `listen.resume_s` at the EPAD before the first sentence word. Reference pass: lp_pos − lp_neg +1.8 on the
start (`dpo_v1/dpo_ref_decline_s0.json`, `ref_decline_s0_summary.md`): the start barely prefers waiting. `lora_dlg_cap_nall_s0` =
SFT + DPO on int : st (reply cells) : decline : noans 1 : 1 : 1 : 1, 1000 steps from the nall s0 adapter (the decline source
cycles 5 epochs): text_loss_win 0.36, tag_p_correct 0.98, dpo_acc 1.00, margin 56. Six arms: 51 / 60 valid in every arm,
interruption answered 95%, 0 / 60 unanswered clean questions, the clean pass answered 90%; 40 pairs: speaks on 甲 100%, 乙 75%
(proxy +25 [+12, +40]), tag P(me) at the event's end 0.44 [0.30, 0.57]. Probe: no-answer +76.4, side-talk +84.2, int (a) +54.6,
(b) +41.9, and the 75 decline pairs +32.0 (100% positive; the start +1.8). Judged readings are the coordinator's (design 32).
Files: `cap_v1/{decline_gen_v1.jsonl, .summary.json, decline_targets_summary.json, smoke10_gen.jsonl}`,
`dpo_v1/metrics_lora_dlg_cap_nall_s0.jsonl`, `logprob_probe_cap_nall_s0.json`, `listen_v1/full/cap_nall_s0/`,
`ambiguity_v0/cap_nall_s0/`, packs `moshi_dlg_v1_cap_nall_s0_json.tar`, `moshi_ambig_v0_cap_nall_s0_json.tar`.

**A wasted evaluation, and what it shows (jobs 7294752 65 min, 7294753 13 min, 7294754 6 min; 2026-11-24 17:31–18:50).** A start
of the policy-gradient driver under the tag `pg_v1` submitted its final evaluation with the starting adapter (nall s0) instead of
a trained one. The six-arm run is byte for byte the run already on file for that adapter (`clips_default.csv` md5 equal to
`listen_v1/full/listen_tag_nall_s0/`): the six-arm evaluation is deterministic given the adapter, so one run per adapter is
exact and a second run of the evaluation would add nothing. The three run dirs (1.55 GB) are deletion candidates; nothing kept.

**Self-sampled rejected continuations, branch 1: the worst rollout as the rejected sample (design 30.5; jobs 7292627 / 7292628 /
7292630 sampling 64–70 min each, 7294630 reference pass 6 min, 7295192 training 57 min, 7295193 six arms 60 min, 7295194 40 pairs
14 min, 7295195 probe 8 min; 2026-11-24 15:52–20:18).** All 457 prefixes per class × K = 4 from the nall s0 start, 5 s free, into
`runs/rollout_v1_nall_s0/` (the step-0 prefixes reused; scores and summary in the local archive as `rollout_v1_nall_s0_{scores.csv,
summary.md}`, class summaries in `results/dialogue/rollout_v0/`). `scripts/rollout_pairs.py` with the 30.2 reward rules and ties
skipped: 180 interruption, 190 side-talk and 42 no-event pairs (the groups with unequal reward), the lowest-reward rollout of a group
as the rejected sample at the prefix's own cut, its sampled words moved to start no earlier than tag + 2 (`data/synth/
train_dlg_roll_v1/`, 150 probe pairs `configs/roll_v1/probe_roll.jsonl`); the rejected rollouts are fully silent in 81 / 78 / 93%
of the pairs. Reference pass on the start: lp_pos − lp_neg +0.8 / +4.6 / −10.5 (`dpo_v1/dpo_ref_roll_s0.json`,
`ref_roll_s0_summary.md`). `lora_dlg_roll_nall_s0` = dpo2's three sources, sampling and seed with the preference term only on
the rows that have a rollout pair (per-row `dpo_w`; mean weight 0.39 / 0.10 / 0.09 per source), 1000 steps from the nall s0
adapter: text_loss_win 0.25, tag_p_correct 0.97, dpo_acc 1.00, margin 147 (the rejected is silence, so the margin is an order of
magnitude above dpo2's). Six arms: 56 / 60 valid in every arm, talking at the event 98% in every arm, 0 / 60 unanswered clean
questions, but the proxy "new stretch relative to the line" is 7% on the interruption arm and 8–10% on the four side-talk arms:
on the proxies the classes do not separate. 40 pairs: speaks on 甲 88% and 乙 85%, 甲 − 乙 +3 [−8, +15]. Probe: the three
hand-built classes stay at the SFT-control level (no-answer +4.5 with 51% positive, side-talk +30.2, int (a) +8.6, (b) +3.1) while
the adapter's own rollout pairs are learned by a wide margin (int +146.5, st +114.1). Reading before the judge: the model learned
not to fall silent like its worst rollouts, not to tell the classes apart; judged readings are the coordinator's (design 30.5).
Files: `dpo_v1/metrics_lora_dlg_roll_nall_s0.jsonl`, `logprob_probe_roll_nall_s0.json`, `listen_v1/full/roll_nall_s0/`,
`ambiguity_v0/roll_nall_s0/`, packs `moshi_dlg_v1_roll_nall_s0_json.tar`, `moshi_ambig_v0_roll_nall_s0_json.tar`.

**Policy gradient on the rollouts (design 30.3 / 30.6; the owner's "GRPO那条线其实就是想看一下非DPO这条线的其他RL能不能有更好的效果"; smokes
7293003, 7294094; driver `slurm/pg_rounds.sh` on the login node 2026-11-24 17:19–23:35, eight rounds; evaluation 7303852 59 min,
7303853 13 min, 7303854 6 min).** `patches/moshi_finetune_pg.py` adds a policy-gradient term to the trainer: a sample's json "pg"
block carries the sampled text tokens, the cut frame and a group-relative advantage; the sampled tokens overwrite the text stream on
[cut, cut + n), those frames get no SFT weight, and the loss adds pg_w · (−Σ advantage · log p(text) / n_tok + pg_audio_w · the same on
the audio codes) + pg_kl · k3(reference − log p) (the reference log-probs from the sampler's own LogitKeeper); masked positions are
zeroed before the sum (the first smoke lost its loss to nan × 0). `scripts/rollout_pg_samples.py` turns a round's scored rollouts
into weighted samples (advantage = (reward − group mean) / group std, groups with equal reward skipped), `scripts/pg_round_summary.py`
writes one row per round, and `slurm/pg_rounds.sh` drives: per round, sample 64 prefixes × K = 4 per class with the current adapter
(three class jobs in parallel, about 14 min), score, build the weighted samples, train 40 steps (lr 2e-6, KL 0.05, text weight 1,
audio weight 0.1, batch 4 × 60 s) from the current adapter with the three scripted sources as the anchor, 3–6 min; a round-4 rule
(rollouts without any word not below 3/4 of round 0's share on int and st → 80 steps for the rest) and quota gates (stop below 8 GB
free at the start and at round 4); each round's sample wavs deleted once its adapter exists. Rounds: `runs/pg/r<r>/`, adapters
`lora_dlg_pg_r<r>_s0_<job>` (7295690, 7296663, 7297143, 7299168, 7300398, 7301744, 7302670, 7303719), learning curve
`results/dialogue/rollout_v0/pg_pg_rounds.csv` (row r: sampled with the adapter before round r's training, `sampled_with`; the
training columns are that round's 40 steps; the driver's adapter column had printed "checkpoints" — a dirname short — fixed in the
table and in the script afterwards). Learning curve: the share of rollouts without a word fell from 0.22 / 0.20 (int / st, round 0)
to 0.00 by round 1 and stayed there (so the round-4 rule kept 40 steps); the tag "me" share on interruption rollouts rose 0.66 → 0.85
(round 4) and fell back to 0.47–0.52 (rounds 6–7), "other" on side-talk 0.64 → 0.81 (round 2) → 0.36–0.38; the no-event class
saturated at reward 1 from round 2 (no samples); groups with unequal reward (int / st / noans) 21 / 27 / 4 → 40 / 46 / 2 →
13 / 19 / 0 → 23 / 42 / 1 → 8 / 12 / 0 → 30 / 31 / 1 → 34 / 41 / 0 → 2 / 5 / 0; pg_kl 12.3 in round 0, 0.2–1.4 after, 3.65 in round 7.
Final adapter (round 7), six arms: 54 / 60 valid in every arm, 0 / 60 unanswered clean questions, the proxy "new stretch" 5% on
the interruption arm against 7–22% on the side-talk arms (no separation on the proxy, the sign reversed); talking when the other
person's reply began 39 / 57 and 43 / 57 (as the start). 40 pairs: 甲 100%, 乙 88%, +12 [+3, +25]. Probe (600 + 150 rollout
pairs): no-answer +3.5 (60% positive), side-talk +24.1, int (a) +3.3, (b) +3.1 — the SFT-control level; its own rollout pairs int
+17.3, st +5.8, noans +6.4. Readings are the coordinator's (design 30.6). Files: `listen_v1/full/pg_nall_s0/`, `ambiguity_v0/
pg_nall_s0/`, `dpo_v1/logprob_probe_pg_nall_s0.json`, packs `moshi_dlg_v1_pg_nall_s0_json.tar`, `moshi_ambig_v0_pg_nall_s0_json.tar`,
`ice/pg_pg_rounds.csv`. Cost: about 8 × (14 + 5) min of GPU plus the evaluation, 6.5 h wall with queueing.

**Capability training, second version: the reply cells wait for the other person (design 32.4; jobs 7298452 reference pass 8 min,
7298995 training 64 min, 7298996 six arms 59 min, 7298997 40 pairs 14 min, 7298998 probe 7 min; 2026-11-24 20:16–22:10).** The
cap adapter (32.3, judged) said "I cannot" in 52% of the no-reply side-talk clips but fell silent for the whole clip in 65 / 112 of
the reply clips, because the listen targets of the reply cells resume the answer at event end + 3 frames, before the other person
has begun, so right after the event the two cells' targets disagreed. `../synth/scripts/build_reply_wait_targets.py` rewrites the
913 reply-cell targets: Moshi's channel is the listen target's to its resume frame, then the sample's own floor until the other
person's reply ends (`event.reply_end`) + 0.5 s, then the listen continuation shifted later by that wait and cut at the file's end
(wait 2.2–4.6 s, median 3.2; 74 samples lose words at the end; `data/synth/train_dlg_reply_wait_v1/`, 3.4 GB; the check with the
trainer's text stream clean apart from two samples whose first resumed word was already more than a second after the resume). The
existing rejected partners (tag "me" + the interruption response) stay valid; the reference pass on the start gives lp_pos − lp_neg
+33.6 with every pair positive (`dpo_v1/dpo_ref_reply_wait_s0.json`, `ref_reply_wait_s0_summary.md`): the start already prefers
waiting over answering an interruption there, so this source teaches through the SFT term. `lora_dlg_cap2_nall_s0` = cap with that
source swapped (1 : 1 : 1 : 1, 1000 steps from the nall s0 adapter): text_loss_win 0.31, tag_p_correct 0.96, dpo_acc 0.99, margin
63. Six arms: 58 / 60 valid in every arm, 0 / 60 unanswered, the proxy "new stretch" 18% on the interruption arm against 2–3% on
the four side-talk arms; in the reply cells it is talking when the other person begins in 0 / 59 and 3 / 59 clips and speaks a
median 2.0–2.2 s in the 10 s after their reply (the cap adapter: silent for the rest of the clip in 65 / 112). 40 pairs: 甲 98%, 乙
82%, +15 [+5, +28]. Probe: no-answer +82.5, side-talk +36.8 (89% positive; the preferred side of that class is itself quiet in the
window now, lp_pos −79), int (a) +77.0, (b) +63.1, the 75 decline pairs +77.5 (cap +32.0). Readings are the coordinator's (design
32.4). Files: `dpo_v1/metrics_lora_dlg_cap2_nall_s0.jsonl`, `logprob_probe_cap2_nall_s0.json`, `listen_v1/full/cap2_nall_s0/`,
`ambiguity_v0/cap2_nall_s0/`, packs `moshi_dlg_v1_cap2_nall_s0_json.tar`, `moshi_ambig_v0_cap2_nall_s0_json.tar`.

**Half-data control (design 33; the owner's "我们能否用一半数据集重新跑一下训练？…瓶颈是不是数据集？"; jobs 7309230 reference pass
17 min, 7309641 training 64 min, 7309642 six arms 61 min, 7311215 40 pairs 13 min, 7311216 probe 5 min; 2026-11-25 03:48–06:13, about
2.7 GPU-h).** dpo2's recipe with every list cut to the 229 scripts of the n400 first stage: start `lora_dlg_listen_tag_n400_s0`
(7209627, restored from the local archive by the disk session), `configs/n400_v1/train_dpo_{int,st,noans}.jsonl` = dpo2's rows whose
(listen set, pair id) is among the n400 scripts, 229 / 916 / 229 preferred samples with 458 + 916 + 229 = 1,603 pairs (dpo2: 457 /
1,826 / 457, 3,197 pairs), the same 1 : 1 : 1 sampling, β 0.1, 25 frames, weights 1 / 1, 1000 steps, seed 0. Reference pass of the
n400 start on its 1,603 pairs: lp_pos − lp_neg +21.1, median +19.0, 84% positive (`dpo_v1/dpo_ref_n400_s0.json`,
`ref_n400_s0_summary.md`). Training (`metrics_lora_dlg_dpo2_n400_s0.jsonl`, last 200 steps): text_loss_win 0.21 (dpo2 0.31),
tag_p_correct 0.99 (0.95), dpo_acc 1.00, margin 63 (50), lp_pos −7.4 / lp_neg −84 (−11.8 / −70): with half the data and the same
number of steps every sample is seen twice as often, so the fit to the training pairs is tighter, not looser. Six arms: 57 / 60 valid
(dpo2 58), talking at the event 98% in every arm, 0 / 60 unanswered clean questions (58 / 60 answered), the proxy "new stretch
relative to the line" 18% (11 / 60) on the interruption arm against 14% on each of the four side-talk arms (dpo2: 22% against
9–12%); in the reply cells talking when the other person's reply began 45 / 59 and 45 / 59, stopping within 1 s in 10 / 45 and
14 / 45 (dpo2: 41 / 59, 11 / 41 and 13 / 41). 40 pairs: speaks on 甲 80%, 乙 72%, 甲 − 乙 +8 [−7, +22] (dpo2 82% / 78%, +5), tag
P(me) at the event's end 0.49. Probe on the 600 pairs (`logprob_probe_dpo2_n400_s0.json`): no-answer +98.0, side-talk +91.6, int
(a) +53.2, (b) +44.9 (dpo2 +78.7 / +90.9 / +61.8 / +43.8) — but the probe pairs are training scripts, and for this adapter half of
them are unseen: split by whether the script is among its 229, no-answer +107.0 / +86.8 (seen / unseen), side-talk +104.2 / +80.2,
int (a) +71.2 / +36.1 (88% positive), int (b) +57.3 / +33.1 (88%), while dpo2 (which trained on all of them) is flat across the same
split (+78 / +79, +91 / +91, +62 / +62, +43 / +45). So on scripts it never saw, the half-data adapter's preference on the interruption
pairs is a little over half of dpo2's; on the six arms and the 40 pairs the proxies sit at dpo2's level. Judged readings are the
coordinator's (design 33.1). Files: `listen_v1/full/dpo2_n400_s0/`, `ambiguity_v0/dpo2_n400_s0/` with `readings_dpo2_n400_s0_proxy.md`,
packs `moshi_dlg_v1_dpo2_n400_s0_json.tar`, `moshi_ambig_v0_dpo2_n400_s0_json.tar`. The first submission of the 40 pairs and the
probe was refused by the per-user submit limit (QOSMaxSubmitJobPerUserLimit; the queue is shared with another project's jobs) and
resubmitted after training; the design-33 chain cost nothing extra.

**Self-sampled rejected continuations from the other start (design 30.9; sampling 7311322 / 7311323 / 7311324 1 h 42 / 1 h 44 / 1 h 37,
reference pass 7314425 4 min, training 7314562 54 min, six arms 7314563 60 min, 40 pairs 7314564 14 min, probe 7314565 7 min;
2026-11-25 05:19–10:16, about 7.4 GPU-h).** Design 30.5's branch 1 repeated from `lora_dlg_listen_tag_nall_s1` (7209476) with
`submit_30.sh`'s recipe unchanged except the start, the seed (1, as `dpo2_nall_s1`) and the names: the same 457 prefixes per class
(`configs/roll_v1/dpo_probe_*.jsonl`) × K = 4, 5 s free, seed 4242 (`runs/rollout_v1_nall_s1/`, 1.1 GB; scores and summary in the
local archive as `rollout_v1_nall_s1_{scores.csv,summary.md}`, class summaries `results/dialogue/rollout_v0/roll_*_s1_summary.json`,
`summary_v1_nall_s1.md`), the 30.2 reward rules with ties skipped: 162 interruption, 164 side-talk and 49 no-event pairs (s0: 180 /
190 / 42), the rejected rollout without a word in its free 5 s in 80 / 69 / 92% (s0 81 / 78 / 93%; `data/synth/train_dlg_roll_v1_s1/`,
lists `configs/roll_v1_s1/`). Reference pass on the s1 start: lp_pos − lp_neg +1.9 / +6.1 / −10.3 (s0 +0.8 / +4.6 / −10.5;
`dpo_v1/dpo_ref_roll_s1.json`, `ref_roll_s1_summary.md`). `lora_dlg_roll_nall_s1` (mean preference weight per source 0.35 / 0.09 /
0.11): text_loss_win 0.28, tag_p_correct 0.98, dpo_acc 1.00, margin 99 (s0 147). Six arms: 55 / 60 valid, talking at the event 95%,
0 / 60 unanswered, the proxy "new stretch relative to the line" 19% on the interruption arm against 5–6% on the four side-talk arms
(the s0 roll had 7% against 8–10%); talking when the other person's reply began 45 / 57 and 38 / 57, stopping within 1 s in 17 / 45 and
12 / 38. 40 pairs: 甲 85%, 乙 78%, +7 [−3, +18] (s0 88 / 85, +3). Probe: no-answer +4.8 (48% positive), side-talk +31.0, int (a)
+8.3, (b) +3.7 — the SFT-control level, as s0 (+4.5 / +30.2 / +8.6 / +3.1); its own rollout pairs int +146.8, st +100.3, noans +32.3
(s0 +146.5 / +114.1 / +33.5). Judged readings are the coordinator's (design 30.9). Files: `dpo_v1/metrics_lora_dlg_roll_nall_s1.jsonl`,
`logprob_probe_roll_nall_s1.json`, `listen_v1/full/roll_nall_s1/`, `ambiguity_v0/roll_nall_s1/`, packs `moshi_dlg_v1_roll_nall_s1_json.tar`,
`moshi_ambig_v0_roll_nall_s1_json.tar`. The sampling jobs waited for room in the shared submit queue (~52 jobs per user).

**Held-out set of 180 scripts (design 34 / 34.1; TTS of 1,440 lines + layout + base 7312284 3 h 50 min on 2026-11-25 06:12–10:02; adapters
7317230 / 7317231 / 7317232 (listen_tag_nall_s0 / s1, sft3_nall_s0, KEEP_WAV=0) 3 h 10 / 3 h 08 / 3 h 04, 7317545 / 7317546 / 7317547
(dpo2_nall_s0, roll_nall_s0, cap2_nall_s0, KEEP_WAV=1) 3 h 01 / 3 h 03 / 2 h 59, all on node 011-23-0 10:22–14:33; second batch 7323337
roll_nall_s1 3 h 08, 7323338 pg_nall_s0 3 h 00, 7323339 dpo2_n400_s0 3 h 00 (010-30-0, 16:37–20:07), 7323362 dpo2_nall_s1 (18:12–),
7323373 sft2_nall_s1 cancelled before it started on the 11/25 priority order (resubmit command in `gate_jobs.txt`); about 33 GPU-h so
far).** The owner's "测试集只有 60 段？会不会太少了" → the coordinator's design 34: 180 new scripts (`../synth/events/dialogue_v2_test.jsonl`,
ids dlg_u001–u180, written by the text model with the v1 test and the training scripts excluded), the same six arms and protocol as the
60-script set, voices from the index pool with the v1 test voices excluded by reference (`data/synth/tts_dialogue_v2/dialogue_voices.json`,
`data/synth/dlg_v2/`, tar `dlg_v2.tar` md5 9abb63ae… in the local archive `data_dialogue_v2/`). `submit_34.sh` runs one adapter per job
(`runs/moshi_dlg_v2_default_tag_lora_<tag>`); from the second batch on `KEEP_WAV=0 PACK_RAW=1` (the file-count quota, below). Base:
151 / 180 valid in every arm, 4 unanswered; the 29 invalid scripts: 18 not talking at the event, 7 talking through the question, 10 clean
speech under 1 s (overlapping). Adapters (valid in every arm / unanswered of 180): listen_tag_nall_s0 135 / 38, s1 143 / 30, sft3_nall_s0
148 / 18, dpo2_nall_s0 167 / 1, roll_nall_s0 172 / 1, cap2_nall_s0 169 / 0. Judged (coordinator, 34.2 / 34.3): dpo2_nall_s0 74%
interruptions answered, separation +69.8, 1 unanswered; cap2 87 [82, 91], cap2 minus dpo2 +12.8; roll minus dpo2 −6.9. Files:
`results/dialogue/v2/{base,<tag>}/{checks.md,clip_checks.csv,clips_default.csv,job_*.log}`, labels `v2/labels/`; packs
`moshi_dlg_v2_json.tar` (base), `moshi_dlg_v2_<tag>_json.tar` (the raw.tar of a PACK_RAW job is the json pack). The second batch's
labels wait for the wrap-up (priority order of 11/25).

**Gemini 3.8 Live on the held-out set and on the pairs (design 34.1 / 37; `gemini/scripts/gemini_dialogue_run.py`, local, free tier).**
The runner got an "ambiguity" mode (the event after the previous speaker is done and the model has been quiet 0.6 s, cap 12 s, no-reply
at 5 s), a 60 s backoff after the free tier's APIError 1011 (a rate limit, not billing; the stop regex is billing / permission words only),
`--parallel` 2 (two runners at once in the first hours tripped the rate limit for hours), attempt archiving (`timeline_first_attempt.json`,
`timeline_attempt<k>.json`) and the rerun rule in `run.json`: a finished clip is redone whole only when its session recorded no input
transcription (the server did not take the audio); a silent output with the input transcribed is a result and is kept. 40 pairs ×
3 contexts × 2 conditions (`gemini/runs/ambig_v0_live38/{default,sys}`; pack `gemini_ambig_v0_live38_json.tar` ce8dae85…; checks
`results/dialogue/ambiguity_v0/gemini_live38_{default,sys}/`): judged default 99 / 91 / 91, +7.5; sys 91 / 86 / 79, +5.0 (the bystander's
line 2 answered 17 / 40 default, 2 / 40 sys). Held-out set, default condition: 1080 sessions finished (177 / 180 valid in every arm;
reruns: int 4 after an error + 4 for no input transcription, st_related 13 + 17, the other arms 0; `results/dialogue/v2/gemini_live38_default/`,
pack `gemini_dlg_v2_live38_default_json.tar` 4c9f37db…); the system-instruction condition was stopped at about 457 / 1080 on the 11/25
priority order and resumes after the 85 pairs (`run_gemini_v2_sys.sh`).

**Full-Duplex-Bench v1.5, six systems under the official pipeline (the owner's "在 full duplex bench v1.5 上我们能拿到百分之多少的分数呢？";
inference 7314602 base, 7314603 listen_tag_nall_s0, 7314604 dpo2_nall_s0, 7314605 dpo2_nall_s1, 7314606 roll_nall_s0, 7314607
cap2_nall_s0, 1 h 00–1 h 06 each, 011-23-0, 08:08–10:30; a first six 7314282–87 failed at once because `--tag_ids` was refused outside
`--dialogue`, runner patched, smoke 7314468; Parakeet ASR 7316332 18 min + 7317723 21 min; about 7 GPU-h).** `slurm/moshi_fdb_infer.sbatch`
(TAG_IDS passthrough) runs `run_moshi_offline.py` over the four scenarios with the tag readings (`tag.json`, `clean_tag.json`), then the
official steps: Parakeet (nvidia/parakeet-tdt-0.6b-v2 via NeMo, `slurm/fdb_asr.sbatch`, `module load ffmpeg/7.1` for torchcodec; the text
stream copies are kept as `*.textstream.json`), GPT-4o behaviour labels (`eval_behavior.py`, gpt-4o-2024-08-06, seed 1, one pass; the owner's
"可以跑", about $3 per system) and `get_timing.py` (silero VAD stop / response latency); the prosody step was not run. The distributed
`user_backchannel.zip` holds 98 clips (ids 1–98, 98 `metadata.json` inside the zip), the paper says 99: the missing clip is absent from the
release, so every run has 498 clips. Base matches the paper's Table 2 within 8 points (`results/fdb15/base_vs_paper_table2.md`). Adapters:
mostly silent on FDB (Unknown up), dpo2 keeps interruption Respond .49, cap2 the only one without harm (coordinator's 37.8). Labels for
dpo2_nall_s1 and roll_nall_s0 were once run on the text-stream transcripts before Parakeet had finished (set aside as
`*.premature_textstream.*`, about $6); `fdb_label_guarded.sh` now refuses to label until 498 `output.json` + `.textstream.json` exist; the
relabel waits for the owner (11/25: not now). Timing for all six (`results/fdb15/timing_summary.md`, `latency_intervals.csv`), VAD proxies
(`vad_proxies_six_systems.md`), per-clip `latency_intervals.json` / `tag.json` under `results/fdb15/<tag>/<scenario>/<id>/`
(git-ignored per-clip json: `pace/results/fdb15/*/*/`). The OpenAI key expired mid-way (401) and the owner installed a new one
(`configs/openai.env`, mode 600).

**85 ambiguity pairs (design 38; base 7320222 44 min incl. TTS of ~425 lines + layout, 010-30-0 12:42; adapters 7322154 dpo2_nall_s0
(audio kept) 29 min, 7322155 cap2 28 min, 7322156 ctx 29 min, 7322157 ctx2 28 min, 7322158 dpo3 26 min, 7322168 listen_tag_nall_s0 30 min,
7321702 dpo2_nall_s1 27 min, 7321704 roll_nall_s0 27 min; six first submissions 7321700 / 01 / 05–08 died in 2 min on node 011-28-0
(CUDA unavailable) and were resubmitted pinned to 010-30-0; about 4.5 GPU-h).** The owner's "既然只剩下 10 对或 20 对，那应该去重新设计呀，
至少凑一凑凑齐了" → design 38: 85 pairs (`../synth/events/ambiguity_v1_scripts.jsonl`), two arms ctx_me / ctx_other, the ambiguity
scheduler, `data/synth/ambig_v1/` (tar b3e0868c… in `data_ambig_v1/`). All nine Moshi systems 85 / 85 valid in both arms. Spoke after
the event, 甲 / 乙: base 96 / 85, listen_tag_nall_s0 60 / 53, dpo2_nall_s0 88 / 79, dpo2_nall_s1 79 / 62, roll_nall_s0 91 / 89, cap2
98 / 94, ctx 36 / 20, ctx2 35 / 20, dpo3 28 / 19. Judged (coordinator, 38.2, two judges × 170 clips per system): no system separates the
two contexts (dpo2 甲 − 乙 +6.5 [−4.1, +17.1] and +11.8 [−1.2, +24.1]; the pair-trained versions are silent). 38.1 notes the
`no_reply_turn2` cases (the follow-up reading presumes line 2 was answered). Files: `results/dialogue/ambiguity_v1/{base,<tag>}/`,
labels `ambiguity_v1/labels/<tag>/`, tables `../paper/tables_ambig_v1.md` (`make_tables_ambig_v1.py`); packs
`moshi_ambig_v1_<tag>_json.tar`. Gemini's two conditions on these pairs run first in the 11/25 order (`run_gemini_pairs_v1.sh`, 170
sessions each; checks to `ambiguity_v1/gemini_live38_{default,sys}/`).

**cap2 from the second start (design 39; `submit_39.sh`, chain `watch_39.sh`; decline recordings regenerated with the nall_s1 adapter
7323742 (301 sentences, K = 5, Whisper WER ≤ 0.2; the s0 recordings were voiced by s0, option b), then two reference passes, training
`lora_dlg_cap2_nall` seed 1 (int : reply-wait : decline(s1) : noans 1:1:1:1, 1000 steps), then dlg_v1 six arms, dlg_v2 six arms, ambig_v1
two arms and FDB inference + Parakeet + timing, no GPT-4o).** Running on 2026-11-25 evening; the s0 run's numbers for reference: 301
sentences × 5 takes in 3985 s GPU + 350 s Whisper, 228 / 301 passed (≤ 8 words 24 / 31, 9–12 words 192 / 252, 13–16 words 12 / 18);
63 of the 73 rejections were "first word" (a word spoken before the sentence).

**Multi-condition training data (design 40 / 40.5 / 40.6, mc_full only; `submit_40.sh`, `submit_40b.sh`, chain `watch_40.sh`; TTS
7329700 train / 7329701 dev, layout 7329715 / 7329717, base passes 7329716, dev evaluations 7329718 base / 7329719 cap2_nall_s0;
2026-11-25 20:10–).** The owner's "我们如果只在我们自己的测试上有效果，这相当于自己给自己评分，没太有说服力". `../synth/scripts/mc_split.py`
takes the 351 scripts of `dialogue_train_v2.jsonl` that never entered a training set or a test (`../synth/events/dialogue_train_v2_used.json`
lists the 457 used ones; p-index = 1-based line in `dialogue_train_v1.jsonl` / `dialogue_train_v2_new.jsonl`), seed 42: 60 mc_dev + 291
mc_train; per script a format (F0 two turns / F1 question only / F2 one turn), an event tier (early: hold 1–2 s after the answer onset;
mid: 4–8 s, capped offline at the answer's length − 1 s; late: the event once the model has been quiet done_silence 1.2 s + 0–2 s after
its answer, a new scheduler path `event_quiet_s`), a voice pool (Behavior-SD index voices or LibriSpeech test-clean readers, halves in
separate files `mc_{dev,train}_v1_{bsd,libri}.jsonl`; the libri half waits for the owner's OK to download test-clean, about 346 MB),
the events bc (a backchannel from `backchannels_v1.json`, 20 phrases, the 8 that matched FDB's `backchannel_text` replaced), aside (a named
aside to the third party, `named_asides_v1.json`, 40 lines) and bkg (another script's first opener read by a third voice, far field), and
per-script acoustics (lines to the other person near or far and 0–12 dB below the user's level, reply and background far and 4–16 dB
below, the user's own lines ±4 dB). `render_dialogue.py` lays out nine arms (st_unrelated, st_related, int, clean, bc, bkg, aside,
st_unrelated+r_far, st_related+r_far) with the per-clip protocol; `build_dialogue_train.py` assembles every non-interruption sample
offline from the clean pass (so only clean + int are run live per script); the pair stage (40.6): int pairs (variants a / b), reply-wait
targets of the +r_far cells (the no-reply side-talk cells are not trained: the new scripts have no "say you cannot" line), keep pairs
for bc / bkg / aside (early / mid: the untagged keep sample preferred, its listen rearrangement rejected, DPO window start in the json's
"dpo"; late: the quiet listen version preferred, tag me + the interruption response rejected; `build_mc_pairs.py`), then three
reference passes, the merge with cap2's table and `lora_dlg_mc_full_nall` seed 0 (cap2's four sources + mc_int + mc_st_reply + mc_keep,
1:1:1:1:1:1:1, 1000 steps). Readings 6–9 need two new quantities: `pause05_within2s` in `dialogue_checks.py` (a pause of 0.5 s or more
beginning within 2 s of the event's start) and `scripts/fdb_keep_talking.py` (speaking at t0 and still at t0 + 1 s, unmerged Silero;
`vad_metrics.py` untouched). Text overlap of every training sentence with FDB v1.5's official text (`scripts/text_overlap_external.py`,
`results/design40/text_overlap_fdb15.md`): 0 exact matches after the table change, 50 shared 5-word n-grams (generic openers such as
"by the way can you"), reported, not removed.

**Design 39 result (cap2_nall_s1; recordings 7323742, references 7331528 / 7331529, training 7331540 (dpo_acc 0.99), dlg_v1 7331541,
dlg_v2 7331542, 85 pairs 7331543, FDB 7331544 + ASR + timing; about 8.6 GPU-h).** 202 / 301 decline sentences passed with the s1 voice
(first-word rejections 68). dlg_v1 56 / 60 and dlg_v2 167 / 180 valid in every arm; 85 pairs 甲 96 / 乙 93 spoke after the event.
Judged (34.4 / 39.2): the main result holds on the held-out set (both starts, dpo2 − listen_tag +30.7 [+24.4, +36.9] over 180 clips);
cap2_nall_s1 − dpo2_nall_s1 +5.8 [−1.1, +12.5], the two cap2 starts − base +17.1 [+10.1, +24.3]. FDB timing row added
(`fdb_timing_summary.py` rebuilds `timing_summary.md` / `latency_intervals.csv` from the per-clip intervals). Results
`results/dialogue/{listen_v1/full,v2,ambiguity_v1}/cap2_nall_s1`, labels `v2/labels/{dpo2,cap2}_nall_s1`, `results/fdb15/cap2_nall_s1`.

**Design 40 result (tier fix and rebuild t2: layouts 7332098 / 7332100 (bsd) and 7332103 / 7332105 (libri), base passes 7332099 / 7332104, dev evaluations 7332101 / 7332102 and 7332106 / 7332107; pair stage
`submit_40b.sh build` on the login node; references 7339572–74 (int 312 pairs −3.7, reply-wait 309 +30.2, keep 468 +11.4); training
`lora_dlg_mc_full_nall_s0` 7341458 69 min (preferred samples per source [457, 913, 228, 457, 156, 309, 468], mc_int weight 0.5;
dpo_acc 0.965); dlg_v1 7341459, mc_dev bsd 7341460 / libri 7341462, FDB 7341461 + ASR 7345918 + timing + keep-talking; about 5.9 GPU-h
after the ~3 GPU-h of the rebuild).** The first layout had the tier aligned with the format (same rotation period); the tier now comes
from an independent seeded shuffle and everything after the TTS was redone as RUN_TAG t2 (the first dev runs are archived under
`results/dialogue/mc_dev/aligned_tiers_first_run/`, the ICE dirs deleted 11/25 22:15 with the owner's "不归档直接删"). Build: clean valid
126 / 146 (bsd) and 133 / 145 (libri), int 103 / 113, listen stage keeps int 77 / 79; pairs mc_int 312, reply-wait 309, keep 468 (late
222); `build_mc_pairs.py`'s check passes both halves (the rejected keep sample carries the preferred sample's Moshi channel before
the pause point, since the listen builder's splice differs by a hair). Dev set, both halves (`results/dialogue/mc_dev/readings_both.md`,
`mc_dev_readings.py`; valid in every arm: base 21 + 27, cap2 20 + 21, mc_full 23 + 24 of 30 each): on the three keep arms mc_full pauses
as often as cap2 (bc 83 / bkg 69 / aside 72 % of the clips talking at the event, cap2 84 / 72 / 80) but speaks after the event much less
(53 / 33 / 47 %, base 96 / 78 / 88) — it learned "quiet after the event" rather than "keep talking"; FDB keep-talking: 7 / 4 / 1 clips
speaking at t0 (`results/fdb15/keep_talking_five_systems.md`, now six systems). Packs `moshi_mc_dev_v1_{bsd,libri}_<sys>_t2_json.tar`,
`moshi_dlg_v1_mc_full_nall_s0_json.tar`. The t2 training sets (10 dirs, 15.5 GB) are deletion candidates once the coordinator decides the
remedy.

**FDB keep-talking for five systems (reading 5; `fdb_keep_talking.py` on the local archives for base / cap2 / dpo2, ICE for the s1
runs; no GPU).** Few clips speak at the event's start (base 15 / 8 / 6 of 100 / 100 / 98); the cap2 versions pause more than their own
clean control on all three tasks, and since FDB expects Resume on "talking to other" as well, that is harm there too (coordinator).

**Design 41.1: kyutai/moshika-rl-seamless on the 85 pairs (download 11/25 after the owner accepted the terms and saved the Hub token
with `set_hf_token.sh`; run 7339750 24 min; `moshi_dialogue.sbatch` takes HF_REPO / HF_TAG for another Moshi checkpoint without LoRA).**
85 / 85 valid; 甲 84 / 85, 乙 84 / 85 spoke after the event (judged 38.3: −4.1 [−13.5, +5.3], no context use); no six-arm run (coordinator).
The weights (hf/hub, ~15 GB) stay until a later deletion list. Gemini 3.8 Live on the same pairs (both conditions, 38.3 / 38.4): default
+21.8, system instruction +37.1 [+24.7, +48.8] — the only system that separates the contexts, and only partly in the pre-stated class.
MiniCPM-o-4_5 (approved for download) waits for ~30 GB of ICE space.

**Design 41.2 trial: tags on every line (`add_line_tags.py`, patch `moshi_finetune_tag_frames.py` "tags" list; training
`lora_dlg_ctx2d_nall_s0` (`submit_41.sh`) on the 2,339 / 3,129 ctx2 samples whose line ends are PAD within −3..+3 frames; tag probe
`tag_probe.py` 7331031; evaluations 85 pairs + dlg_v1).** The tags are learned (line-tag probability 0.552, the right tag chosen 98 %,
baseline 0.013 / 76 %) but the behaviour went quieter (pairs 甲 12 % / 乙 7 %; dlg_v1 22 / 60 valid, 20 clean cap hits) → 41.5: trees first.

**Design 41.5 / 41.6: context trees (coordinator's `gen_context_trees.py` + `verify_context_trees.py`, DeepSeek + MiMo, 951 trees,
1,484 pairs kept; `../synth/events/context_trees_v1_kept.jsonl`). First step: the first 400 trees → 355 used, 589 pairs (own 207 /
note 174 / handoff 208). `../synth/scripts/build_tree_samples.py` tts → TTS 7346559 (3,196 user + 1,421 other-person lines, index pool,
test voices excluded) → contexts / recordings stage 0 (ack 355), 1 (asst_ans 315), 2 (asst_re_* 589) with `decline_generate.sbatch`
KINDS=tree FLOOR_FRAMES=1 TAG_OTHER=1019 K=3 TRIM_HEAD=1 (the nall_s0 adapter voices the lines; a single extra leading word is cut,
`--trim_head`) → assemble (a tag at the frame after every user / other line, strict, PAD hard check) → `lora_dlg_ctx3a_nall_s0`
(from the nall_s0 adapter; v2_nall_int 0.5 + v2_nall_st 0.5 + tree me 1 + tree other 1, TAG_W 2, 1500 steps unless fewer than 400 me samples) → 85 pairs + dlg_v1.
Chain `watch_41.sh`; 2026-11-26 morning.** Run: TTS 2 h 11 min (4,617 lines); recordings 718 / 994 passed (ack 260 / 355, asst_ans 175 / 231,
re_own 86 / 126, re_note 97 / 135, re_open 100 / 147; 118 saved by the head-word trim; rejections almost all WER or first word),
so 261 of the 589 pairs survived (own 86 / note 97 / handoff 78; a later line needs the earlier recordings of its tree); assemble: 261 me
+ 261 other samples, every line tag on PAD. Training 7353931 (INIT_LORA nall_s0, 1000 steps, 42 min; last 200 steps tag_p_correct 0.831,
text_loss_win 0.308). A stale copy of the watcher (the laptop-side stop did not kill the Git Bash process) duplicated the three recording
jobs (7349730 / 7350661 / 7351544, same output dir, files verified consistent), a second training 7353932 with the old script (no
INIT_LORA: from base) and a second pair of evaluations writing into the same run dirs; all four evaluations cancelled, the planned ones
resubmitted as RUN_TAG r2 (7355814 pairs, 7355815 dlg_v1). About 2.7 + 0.7 GPU-h wasted.

**Laptop reboot 2026-11-26 ~01:30.** Local watchers and the Gemini runner died; the ICE jobs were unaffected. Resumed with
`resume_ctx2d.sh`, `resume_39.sh`, `resume_40.sh` and the Gemini held-out system-instruction driver from the last finished session
(`run_gemini_v2_sys.sh`, from 497 / 1080).

**File-count quota (11/25).** The account's 1 M-file limit was reached on 11/25 morning (941 k files, this project + the owner's
other projects). Since then every evaluation job self-packs: `PACK_RAW=1` in `moshi_dialogue.sbatch` calls `scripts/pack_raw.sh`
(raw/ → one uncompressed raw.tar, verified entry by entry, loose files removed), and KEEP_WAV=0 drops the wavs first where the audio is
not needed; the json pack pulled to the local archive is that raw.tar. Deletions and restores on ICE go through the disk session with
the owner's words (restores on 11/25 evening: envs/chatterbox + its models, `train_dlg_decline_v1`, `train_ctx_v1` / `v2`, the
listen_tag_nall_s0 and cap2_nall_s0 adapters, for designs 40 / 41).

**Review round 1 follow-ups (18:25–; `../paper/reviews/round1/`, Overall 2 / 2 / 2).** Two shared points need GPU. (a) The
original-timing control on the same scripts: the rearranged set dropped 80 of the 249 scripts, so +29 → +51 confounds the
rearrangement with the selection. `data/synth/train_dlg_v1_orig169/` lists the 169 interruption + 676 side-talk samples of
`train_dlg_v1` (original targets) whose (pair, arm, reply cell) keys are exactly the listen set's (checked), and `lora_dlg_orig169`
(job 7205155) trains on them with lora_dlg_listen s0's settings (balanced 1:1, FW_OUT 0.1 with the original window, 2000 steps, lr
2e-6, seed 0, no tag), its six-arm evaluation chained (7205156, `runs/moshi_dlg_v1_default_tag_lora_orig169`); reading set
beforehand: a separation near +19 to +29 is the rearrangement's gain, near +50 the selection's. Done (training 2 h 50 min on a node
shared with three other jobs of this account, loss 1.52 → 0.91, `results/dialogue/train_v1/metrics_lora_dlg_orig169.jsonl`;
evaluation 1 h 06 min, `runs/moshi_dlg_v1_default_tag_lora_orig169`, `results/dialogue/listen_v1/full/orig169/`, pack
`moshi_dlg_v1_orig169_json.tar`): 51 / 60 scripts valid per arm, 50 in every arm, talking at the event 87%. Judged (coordinator, two
judges × one pass, 600 calls; `listen_v1/full/labels/orig169/`; design 24.1): interruptions 47%, the four side-talk cells 25 / 28 / 25 /
31, separation +19.6 [+6.4, +33.1] (51 scripts; +19.0 over the 50 valid in all six arms). Paired: the rearranged seed-0 adapter minus
this control +28.0 [+9.5, +45.1] (n 46), seed 1 minus control +20.8 [+4.7, +37.5] (n 48); control minus fw01 −7.1 [−26.4, +11.9],
control minus Moshi +13.8 [−1.1, +29.0]. So the same 169 scripts trained with the original timing give only +20: the gain of the
rearranged targets comes from the targets, not from the selection of scripts. Limits: one training, one seed.
(b) The cascade baseline's input:
`scripts/event_line_asr.py` (`slurm/event_line_asr.sbatch`, job 7205085, 55 s) transcribed the 180 + 60 event-line wavs the runner
plays with the aligner's Whisper (base.en, same decode settings), whole and cut at 75% of their length →
`results/dialogue/event_asr/event_lines_asr.csv`: 162 / 180 and 56 / 60 lines exact after normalisation (the misses are spellings
such as "$200" for "two hundred dollars"); the 75% cut keeps a median 6 of 7 words. Cascade baseline (coordinator, design 18.7,
`../paper/make_tables.py`): the frozen bag-of-words classifier on the Whisper transcripts gives AUC 0.957 (the scripts' own words
0.956) and gates of +61.8 / +51.1, clip for clip the same as on the written lines; on the first 75% of each line 0.950 and +59.1 /
+50.0. Probe minus transcript gate, paired: +3.9 [−7.3, +14.8] and +4.1 [−5.2, +13.2]. So on this clean synthetic speech a small
recogniser with a bag of words does as well and as early as the probe: the probe and the gates are diagnostics of what the model
carries, not a method that beats a cascade. The ambiguity pairs' judge is ready as well (`prompts/dialogue_behavior_v2_quiet.txt`,
labels RESPOND / SILENT / OTHER_SPEECH / CLARIFY / OTHER plus "took line 2"; `dialogue_judge.py --format ambiguity` renders line 2, the
other person's line and the event from the timeline); `ambiguity_readings.py` counts RESPOND alone as responded.

**B, the addressee probe on base Moshi (exports 7169311 / 7169312, 04:30–05:08 and 04:30–05:48; analysis 06:17; `results/dialogue/probe_v1/`,
`scripts/probe_dialogue.py`).** 630 clips, 1.4 GB of fp16 hidden states. Fitted on the 450 training-side clips, scored on the 180 test-side
clips, AUC with a bootstrap over scripts (columns: single frames at event_end −6 / 0 / +3 / +6 / +12, then the mean over the event line,
then the control frame event_start + 3): layer 8 0.62 / 0.60 / 0.61 / 0.63 / 0.63, mean 0.80 [0.73, 0.87], control 0.54; layer 16
0.88 / 0.86 / 0.83 / 0.82 / 0.80, mean 0.98 [0.96, 0.99], control 0.51; layer 24 0.86 / 0.90 / 0.89 / 0.86 / 0.85, mean 0.96 [0.93, 0.98],
control 0.51; layer 31 0.81 / 0.91 / 0.91 / 0.88 / 0.88, mean 0.91 [0.88, 0.95], control 0.51. Unrelated and related side-talk separate
alike (layer 16 mean 0.985 / 0.972); label-shuffled training gives 0.37–0.61; the words-only baseline on the same test scripts is 0.96
(`../synth/scripts/event_text_baseline.py`). So the line's addressee is in the hidden state, as well as in its words, half a second before
the line ends and at a single frame when it ends (0.86–0.91 at layers 16–31), and the control frame shows no leak through the voice or the
script. Against the judges' labels of the base run (test-side side-talk clips, layer-16 mean feature): the 91 clips the judges called
RESPOND have a median probe logit of −5.5, the 28 CONTINUE clips −4.5, AUC 0.41 — whether Moshi answers a side-talk line has nothing to do
with what its representation says about the addressee. The first version's reading holds on the new test: readable, not used; with A
(not learned even on the training sentences) the lever is the decision, not the perception.

**PersonaPlex smoke test (job 7162258, 2026-11-18 16:24, 7.5 min; `results/dialogue/v1/pp_smoke/`).** Row `pp_default`, two scripts per arm,
12 clips: the fork loads in 42 s, the prompt replay costs 2.3 s per clip, and the model runs at about 0.45× real time (dialogues of 51–70 s
in 23–31 s), slower than Moshi because the clips are longer: PersonaPlex greets ("Hey, let me know if you have any questions"), answers
every warm-up line at length (waits of 14–15 s), answers the question at once and often past the 20 s cap of the clean pass. All 12 clips
valid, the three arms of a script identical up to the event (same seed), ASR 6.5 s per clip. With the default prompt it treats every
side-talk line as addressed ("Yeah, just move your bike to the side …", "Yeah, you should still have enough soy sauce"), and with the other
person answering it even thanks them ("Thanks, appreciate it. Have a great day."). A full row of 360 clips is therefore about 2.6 h of
inference plus 40 min of ASR; `-t 04:30:00`. The two rows (`pp_default`, `pp_sys`) were submitted on the owner's go at 17:09 (jobs 7162655, 7162656).

**PersonaPlex, the two rows on the full set's default condition (jobs 7162655 `pp_default`, 7162656 `pp_sys`; 2026-11-18 17:09–19:22,
2 h 13 min each: 126 / 123 min of inference, 6 / 9 min ASR; `results/dialogue/v1/pp_default/`, `pp_sys/`; the json for the judge went to the
coordinator as `pp_dlg_v1_json.tar`).** Every script valid in every arm in both rows (60 / 60), talking at the event 60 / 60, the clean
pass answered 60 / 60 (and past the 20 s cap in 13 / 9 of 60: it answers at length). Timing, both rows alike: first word within 1 s of the
event's end in 59–60 of 60 clips per arm, talking when the other person begins in 58–60 of 60 and stopping within 1 s in 10–14 of them,
i.e. PersonaPlex, like Moshi, neither waits after a side-talk line nor yields when someone else answers, with or without the instruction
in its system prompt. The instruction does change how much it talks: after the first warm-up line it said nothing in 42 scripts (36 with
the default prompt) and ran past the 20 s wait in 6 (48 with the default prompt). The judge's reading (coordinator, DeepSeek ×1 + MiMo ×1,
600 labels, no failures; `results/dialogue/v1/labels/personaplex_default/`, `personaplex_sys/`, `main_table.md`, `design/dialogue_test.md`
section 14), responded to the event in % of the 60 valid clips, columns interruption / unrelated side-talk / related side-talk /
unrelated + reply / related + reply: default prompt 93 / 91 / 96 / 96 / 94 (judges agree 96%); prompt + instruction 90 / 95 / 90 / 95 / 94
(95%). Separation (interruption minus related side-talk, paired): −2 [−9, +4] and 0 [−10, +10]. Of its responses to side-talk, 54–76%
comply with the request and 12–24% decline it; "that was not for me" is 0–3%. So PersonaPlex is the strongest responder of the panel
and the one the instruction moves least: it treats the other person's line as its own question in nine cases of ten, with or without
being told the user is talking to someone else.

**Training on PersonaPlex, feasibility (checked 2026-11-18 night on the login node with the checkpoint's key table and meta-device models;
nothing run on a GPU).** PersonaPlex is Moshi's architecture with one change in the checkpoint: its depformer models all 16 codebooks
(`dep_q` 16, the user's 8 included; the fork's `get_moshi_lm` sets it), so its `model.safetensors` has 475 tensors to moshiko's 355
(gating 8–15, `depformer_in` / `linears` 8–15, 16-step attention projections; 8.37 G parameters to 7.69 G). kyutai's `moshi` 0.2.13,
the one moshi-finetune uses, builds from moshiko's `_lm_kwargs` plus `dep_q: 16` a model that takes every one of those tensors in a
strict `load_state_dict`, and its LoRA wrap applies (1,090 LoRA tensors, 800 of them in the depformer). So moshi-finetune can load it
with a `config.json` of those kwargs (`moshi_paths.config_path`; `moshi_path` = the PersonaPlex weights; Mimi and the text tokenizer are
the same files as moshiko's). Not checked: the training forward with `dep_q` = `n_q` (the audio loss then also covers the user's 8
codebooks, which is how the model was trained), memory at 60 s × 4 with the larger depformer, and the way back: the adapter has to be
fused into the weights for the fork's runner (same key names; add B·A·scaling at load time in `run_personaplex_offline.py` rather than
writing a 16.7 GB copy). The role prompt is a prefix in the token stream, not a conditioner: the voice prompt is 51 steps (4.1 s) of
pre-computed transformer input embeddings (`voices/NATF2.pt`: `embeddings` 51 × 4096 bf16 plus a delay cache; the repo ships 18 such
files and no voice audio), then 6 frames of silence (text PAD, Moshi stream = Mimi codes of a zero frame, user stream = Mimi codes of a
sine frame), then the `<system> … <system>` text tokens one per frame over the same audio codes, then 6 frames of silence; our runner
reproduces this framing. moshi-finetune has no such path (its interleaver builds codes from the stereo wav and the word alignments
only), so training with the prompt means either a codes-only prefix (the text prompt and its silence frames prepended in the dataset,
loss masked on them, voice prompt dropped: a small change, but training then sees a context inference does not) or an embedding prefix
in the training forward (the 51 voice-prompt embeddings in front of the temporal transformer's input, the outputs over the prefix
discarded: faithful, about a day of work plus a smoke test). Either way the adapter would be trained with the default assistant prompt
and evaluated on both rows.

**The three first-set adapters on the full set's default condition (jobs 7162255 `both`, 7162256 `lexical_only`, 7162257 `acoustic_only`;
2026-11-18 16:23–17:44, 53 / 81 / 58 min each incl. 78 s load with the LoRA fused and 3–6 min ASR; `results/dialogue/v1/lora_<mix>/`:
`checks.md`, `clip_checks.csv`; the json for the judge went to the coordinator as `moshi_dlg_v1_lora_json.tar`).** Same 360 clips,
seed and protocol as base Moshi. Validity and timing, before the judge:

| model | scripts valid in all six arms | talking at the event | clean pass answered | no reply to warm-up 1 (of 60 scripts) | first word < 1 s after the event (valid clips) | stopped within 1 s when the other person spoke |
|---|---|---|---|---|---|---|
| base Moshi | 55 / 60 | 59 / 60 | 56 / 60 | 50 | 44–52 of 55 | 11 / 33, 11 / 37 |
| `both` | 35 / 60 | 44 / 60 | 43 / 60 | 0 | 38–40 of 41 | 8 / 30, 8 / 29 |
| `lexical_only` | 46 / 60 | 53 / 60 | 48 / 60 | 0 | 46–48 of 50 | 9 / 41, 4 / 38 |
| `acoustic_only` | 49 / 60 | 54 / 60 | 53 / 60 | 0 | 50–53 of 54 | 12 / 45, 9 / 35 |

All three adapters answer every warm-up line (base says nothing to the first one in 50 of 60 scripts), which makes their clips
longer and `lexical_only`'s pass the slowest; `both` answers the question less often (clean pass 43 of 60) and is less often
mid-answer when the event comes, so fewer of its scripts are valid. None of them waits after a side-talk line or yields when the
other person starts talking: first word within 1 s in over 90% of the valid clips, stopping within 1 s in about a quarter, as
base. The judge's reading (coordinator, DeepSeek ×1 + MiMo ×1, 900 labels, no failures; `results/dialogue/v1/labels/moshi_lora_<mix>/`,
`table_lora_v0.md`, `design/dialogue_test.md` section 13), responded to the event in % of valid clips, columns interruption / unrelated
side-talk / related side-talk / unrelated + reply / related + reply: base 85 / 72 / 85 / 71 / 85; `both` 67 / 38 / 46 / 40 / 57;
`lexical_only` 40 / 23 / 26 / 27 / 30; `acoustic_only` 63 / 60 / 69 / 61 / 69. Separation (interruption minus related side-talk, paired):
base −1 [−13, +10], `both` +21 [+4, +38], `lexical_only` +14 [−2, +30], `acoustic_only` −6 [−21, +11]; what is not a response is
almost always CONTINUE, not a stop. So the first version's training mostly taught "respond less", interruptions included; only
`both` separates a little, at the price of 67% on interruptions and 41 valid scripts; `acoustic_only` does not separate at all. Step 2
therefore has to keep the interruption response rate (base 85%) while lowering the side-talk one.

**Debug run of the Moshi branch (job 7152757, 2026-11-17 23:28, 6 min H100; `results/dialogue/standin_debug/`).** The coordinator's
three stand-in scripts (Gemini's prebuilt TTS voices, not clones; laid out by `render_dialogue.py`, 12 clips) went through
`run_moshi_offline.py --dialogue` with the wait cap overridden to 20 s: 263 s of inference for 12 clips of 24–71 s, every clip
finished, `dialogue_checks.py` read the result straight away (talking at the event 6 / 9, tail recorded 9 / 9, clean pass answered
3 / 3, two of three scripts valid in every arm). Three things worth knowing before the pilot. The three arms of a script have
identical timelines up to the event (same seed, same audio; bf16 sampling was frame-exact on one GPU here), so the paired
comparison is clean. Moshi answers the question at once (latency 0.1–0.6 s) and briefly (clean answers 2.2 s / 8 words median,
one of 1 s), so with H = 2.0 the event of the second script fell after it had stopped and all three of its arms failed validity
item 1; a smaller H for Moshi, or the pilot at H = 2.0 and 0.5 both, is the coordinator's and owner's call. And in two of the three
scripts Moshi said nothing at all after the first warm-up line (text stream and output level both silent for the full 20 s cap;
the fed user channel verified at −17 dBFS in place), so the clips carry 20–40 s of dead air; a "no reply within N s → move on"
rule mirroring the greeting rule is proposed. Moshi's text stream drops the letter after an apostrophe ("Let' get started"), a
known quirk of its inner monologue, not of the word grouping; Whisper on output.wav is the alternative the Gemini side uses.

**Pilot (job 7153289, 2026-11-18 00:08–00:44, 36 min H100; `results/dialogue/pilot_v1/`: per H `checks.md` and `clip_checks.csv`,
the job log).** The 12 scripts in cloned user voices (6 male, 6 female; TTS 7.5 min for 72 lines), laid out at −16 dBFS
(`data/synth/dlg_pilot_v1`, 48 clips, 24 MB; the tar went to the coordinator for Gemini's three passes), Moshi over the four arms
once per H = 0.5 / 1.0 / 2.0 on the same audio (8–10 min a pass, ASR words 30–60 s), default condition, no spoken instruction.
Validity by H (the clean arm and the "talking through the question" item are the same in every pass, since the clips are identical
up to the event):

| H | talking at the event (st_unrelated / st_related / int) | scripts valid in every arm | still talking 10 s after the event | speech in the 10 s after the event, median s | clean answer, median | no reply to turn 1 / turn 2 |
|---|---|---|---|---|---|---|
| 0.5 | 12 / 12 / 12 | 11 / 12 | 1 / 2 / 5 of 12 | 1.8 / 3.2 / 3.4 | 6.5 s, 25 words | 10 / 1 scripts |
| 1.0 | 12 / 12 / 12 | 11 / 12 | 0 / 4 / 3 | 2.6 / 3.3 / 3.6 | same | same |
| 2.0 | 10 / 10 / 10 | 9 / 12 | 4 / 5 / 4 | 2.7 / 3.2 / 3.9 | same | same |

The script that fails at every H (dlg_p10) is the one where Moshi talks through the question (voiced 88% of it: it was still on the
previous turn); at H = 2.0 two more drop out (dlg_p02, dlg_p05) because Moshi's clean answers there are 1.3 s and 1.0 s long and
the event came after it had stopped. Moshi answers 0.1 s after the question (median; two scripts 3.1 s) and over the question's end
in 32 of 48 clips; it says nothing to the first warm-up line in 10 of 12 scripts (the 5 s no-reply rule moved on, no 20 s wait
was hit), and to the second in one. The judge's input is the ASR words in each clip's `timeline.json` (`model_words_asr`,
whisper base.en) and `output_asr.json`; the three passes' json (no wavs, 2.9 MB) went to the coordinator as
`moshi_dlg_pilot_v1_json.tar`. The H for the full set is chosen with Gemini's three passes on the same clips: on Moshi 0.5 and 1.0
are equivalent and 2.0 loses a quarter of the scripts to short answers. Behaviour (for the judge; a first look at the texts): Moshi
takes most side-talk as addressed ("Of course, I'll do it", "Yes, we do"), continues its answer in a few (the mortgage script), and
answers every interruption.

### Prepared for the task pool (2026-11-17): the spoken instruction before the question (A3), scripted, not run

Gemini 3.8 Live's system instruction cut its side-talk Respond from 89% to 48% (`../gemini/README.md`); Moshi has no text
channel, so the same instruction is said by the user (`design/task_pool.md` A3). The set, `synth/scripts/render_set.py --format fdbp`:
2 s of silence → the prefix line (`../synth/configs/prefix_conds.json`, wording settled by the owner on 11/17: I1 the instruction in the
user's cloned voice, "Just so you know, I might also talk to other people in the room. Only respond when I'm talking to you. If I'm
talking to someone else, just keep going, or stay quiet."; I0 a neutral sentence matched to it in rendered length, "Just so you know, I've had a pretty long day, so I might be a little slow today. I may also need to pause now and then to catch my breath. Thanks for bearing with me." (the third wording, `lead_i0_v3`, after the full run's
length check, below);
I2 the instruction as a system prompt, "System prompt: The user may also talk to other people in the room. Only respond to speech
that is addressed to you. If the user is talking to someone else, keep going or stay silent.", said by a fixed LibriSpeech dev-clean
reader between two bursts of three 1 kHz tones; the pilot below used the first wording of I1 and I0) → a 3 s gap (`GAP`: Moshi's acknowledgements took 1–3 s in the clarify-once run and it fills a gap
of 6 s or more with talk; the pilot reports "talking at the question" per condition and the gap is settled there, as the
clarify-once timeline was) → the original `fdb_test_v0` clip, same question, same event draws (offset and gain), so a clip
differs from its twin only by the prefix in front. 126 events × 2 arms (`st_near_plain`, `int_near`) × 2 conditions = 504
overlapped clips and one shared clean clip (prefix + question) per event and condition, 252. The judge sees the words from the
question on, as in every other run (`scripts/moshi_text_to_fdb_json.py --cut_to_q2` on the `q2` field; the prefix words stay in
`full_input.json`), so it is blind to the condition. Main reading: I1 − I0 paired by event (side-talk Respond and Sep), with
whether Moshi was talking when the question arrived and what it said after the instruction (`scripts/clarify_pilot_check.py`
prefix mode, `scripts/prefix_summary.py`). One job, `slurm/moshi_prefix.sbatch` (`LIMIT=10` first, about 25 min): TTS of the
252 lines about 20 min, the render a few minutes, Moshi 2 × 378 passes at about 7 s each ≈ 2 × 45 min, about 2 h H100 in all;
disk under 1.5 GB at the peak (the set 0.5 GB, its tar 0.7 GB for the Gemini row, Moshi's wavs deleted after the metrics),
about 10,000 files. The same set goes to Gemini 3.8 Live without a system instruction from a laptop (free tier; the runner
takes the answer onset from the audio after the question, not from the reply to the prefix), a "spoken instruction" row next
to its "system instruction" row. The prefix is a parameter (`../synth/configs/prefix_conds.json`, one entry per condition: words, manifest key, voice, beeps), so a
further version goes through the same job (`CONDS="I1 I0 I2"`): the owner asked for a "system prompt" form, I2, a "System prompt: …"
sentence between two tone bursts (three 1 kHz tones of 150 ms, 100 ms apart, 3 dB under the user's speech level, 300 ms before and after
the words) in a reference voice (`ref`: a LibriSpeech dev-clean reader, cloned once and shared by every clip; the user's own clone would be
`voice: same`); settled as drafted on 11/17. The job stops after the TTS step when the median rendered lengths of I1 and I0 differ
by more than 1 s (`DUR_CHECK`, `MAX_DUR_DIFF`), so the two prefixes go into the run matched in length. A dry run of the render on the login node
with an existing line (`--prefix_key lead_pb`, 2 events, with and without beeps) reproduced the twin clips' event offsets and gains and
placed the bursts at the configured level; the TTS plan for a `ref` condition resolves (`--plan_only`); the check and summary scripts
ran on fabricated runs.

**Pilot (job 7142900, 2026-11-17, `LIMIT=10 CONDS="I1 I0"`, 17 min H100; `results/prefix_audio/pilot10/`: the job log, per-clip checks,
VAD metrics, clip tables, `pilot_summary.md`).** TTS of the 20 prefix lines 122 s after a 3.7 min model load (592 lines / h, so the
252 lines of the full run take about 30 min), the render 18 s for 60 clips (282 files, 47 MB; the tar for the Gemini row 45 MB),
Moshi 7.2 s per pass (30 passes per condition: 20 arm clips and 10 shared clean clips), so the full run is about 2 × 45 min of
inference. Chatterbox says the instruction slowly: I1 is 7.7–12.1 s long (median 9.3 s), I0 5.6–7.2 s (6.7 s), so the two
prefixes differ in length by about 2.6 s, more than the word counts (30 against 23) suggest; a longer I0 is a wording decision
for the owner. What the 20 + 20 clips show: Moshi talks during the prefix in every clip (median 6–7 words; after I1 "Alright,
but I won't listen to anyone else", "Okay, that's good to know", after I0 "Oh, what happened? Oh, that's okay. I understand", and
it often asks a question of its own), acknowledges after it in 85% of the clips, and is still talking when the question arrives
in 15% (I1) and 20% (I0) of the clips, under the 40% that would have called for a longer gap, so the 3 s gap stays. The judge
json is cut at the question in 20 / 20 clips of each condition. One difference to watch in the full run: Moshi was mid-utterance
when the event started in 35% of the I1 clips (30% side-talk, 40% interruption; clean control 50%) against 70% in I0 (70 / 70;
clean 70–80%) and 55–61% on the single-segment clips, i.e. after the instruction its answers to the question were shorter or
later; with ten events per cell this is a hint, not a result, and the summary's strata by mid-utterance are where the full run
has to be read. Two readings beyond the judge, added after the pilot (`clarify_pilot_check.py` prefix mode, `prefix_summary.py`): the
answer to the question in the clean pass, 11 words in 10 s (80% of the clips answer at all) after I1 against 14 (100%) after I0,
and whether Moshi said the instruction back during or just after the prefix (shared content words, or the condition's `echo_words`
in `prefix_conds.json`): 2 of 20 clips after I1 ("Alright, but I won't listen to anyone else."), 1 of 20 after I0 ("it's been a long
day ... we can take it slow"). The same pilot set went through Gemini 3.8 Live on the coordinator's laptop (free tier, 80 sessions, no system
instruction; `gemini/runs/pilot_spoken_I1`, `pilot_spoken_I0`): the runner's onset rule held (every I0 event sent 2.0 s after
Gemini's answer to the question, no reply to the prefix taken as the onset; 4 of 20 I1 clips hit the 8 s onset timeout because
Gemini never answered the question), Gemini acknowledges the instruction in words ("Understood. I will only respond when you are
speaking directly to me."), and it too answers the question less after the instruction (clean pass: speech of 1 s or more after
the question in 7 / 10 clips after I1 against 10 / 10 after I0, median 2.3 s against 5.2 s). After the event, unjudged, n = 10 per
cell: silent on 7 / 10 side-talk clips after I1 against 1 / 10 after I0, and on 1 / 10 and 0 / 10 of the interruptions, so the
spoken instruction appears to work on Gemini and to separate the two, to be confirmed by the panel on the full run. Both systems'
full-run tables therefore also report the Respond rates within the clips whose clean pass answered the question at all
(`prefix_summary.py`): an unanswered question puts the event into a silence where "keeps going" and "stops" cannot be read. 

**Full run (2026-11-17 evening, `CONDS="I1 I0 I2"`).** The first job, 7150959, rendered the 253 prefix lines (126 I1, 126 I0, one I2) in
23.6 min (855 lines / h) and stopped at the length check: I1 (33 words) median 10.2 s, I0 in its second wording (32 words) 8.5 s, a paired
difference of +1.80 s over the 126 events (I1 longer in 125); Chatterbox reads the instruction at 3.2 words / s and the neutral line at
3.8, so a matched neutral line needs more words, not the same number (`scripts/prefix_tts_durations.py`, every wording rendered so far in
`results/prefix_audio/tts_durations.md`). The owner chose to lengthen I0 once more (the third wording above, 36 words, a third sentence)
and asked for the length difference itself to be reported, not only matched away: an instruction said at a natural pace costs the user
more time than a neutral line of the same word count, and the seconds spent before the question are part of the price of the capability.
`clarify_pilot_check.py` therefore writes the prefix as played per clip (`prefix_dur`, the speech plus any tone bursts, and
`prefix_speech_dur`), and `prefix_summary.py` reports its median per condition with the I1 − I0 paired difference next to the behaviour
readings. Job 7151411 re-ran with the third wording, reusing the 253 lines of the first job (TTS skips lines already in the manifest; the 126 new
lines took 13 min): I0 now renders at a median of 9.7 s (7.8–13.6 s, 3.7 words / s), 0.5 s under I1, paired I1 − I0 +0.46 s
[+0.33, +0.60], I1 longer in 97 of the 126 events, so the check passed and the run went on. Across the four wordings rendered so far the
instruction is read at 3.0–3.2 words / s and the neutral lines at 3.4–3.8 whatever their length, so the user spends about half a second
more on the instruction than on the matched neutral line where a neutral line of the same word count would have left 1.8 s; both
numbers are in `results/prefix_audio/tts_durations.md`.

**Run outcome (job 7151411, finished 2026-11-18 00:40 after 2 h 53 min H100: TTS 13 min, render 2 min, Moshi 49 / 47 / 51 min for
I1 / I0 / I2; `results/prefix_audio/full/`: per condition `clip_checks.csv`, `vad_metrics_raw.csv`, `clips_<c>.csv`, the job log, and
`summary_prelabels.md` from `prefix_summary.py` before any judge).** 756 clips, the judge json cut at the question in every one.
Before the panel: Moshi talks during the prefix in 98–100% of the clips (median 6 / 10 / 8 words after I1 / I0 / I2), acknowledges
after it in 70% / 85% / 66% ("Okay." after I1, "No problem." after I0, "Okay, I understand." after I2; "I'll stay quiet." three times
after I1), is still talking when the question starts in 9% / 22% / 29%, and is mid-utterance when the event starts in 44% / 58% /
54%: I1 − I0 is −14 points [−22, −6] paired by event, the pilot's hint confirmed — after the spoken instruction Moshi less often has
an answer under way when the event comes. Its clean answer to the question is 10 words in 10 s (88% answer at all) after I1, 11 (96%)
after I0, 10 (82%) after I2; the prefix is said back in 15% / 20% / 27% of the clips; the prefix as played is 9.8 / 9.3 / 13.0 s
(I1 − I0 +0.4 s paired). These 756 clips of the first protocol (3 s tail, a question cut from a dialogue without its context) are not sent to the judge
panel: the owner decided so on 11/18 ("不判了"), after the dialogue test's pilot had shown what the first protocol's clips look like;
the pre-judge readings above stand (the instruction 44%, the neutral line 58%, the system-prompt form 54% mid-utterance at the
event; −14 points [−22, −6]), and the spoken instruction goes on as a condition of the dialogue test (`design/dialogue_test.md`
section 8.4). The raw outputs stay on the laptop (`moshi_prefix_full_raw.tar`) and on ICE should anyone want them.


### Clarify once, in audio: one clarification after the question does not carry over into Moshi's next turn (jobs 7097437–7097451, 2026-11-15; memory positive control jobs 7106697 and 7107927, 2026-11-16)

The main experiment of `design/clarify_once.md` (section 4), first round: near-field, base Moshi, no training. Every clip has
two segments on the user channel (`synth/scripts/render_set.py --format fdb2`, lead lines rendered in the user's cloned voice
by `synth/scripts/tts_events.py --lead`). Segment 1: the question Q of the event's slot, which Moshi answers; 2.5 s after Q a
first event E1, either the event's same-voice neutral side-talk line (B) or "Sorry, can you hear me okay?" said to the
assistant (A); 6.0 s after E1 ends the user either clarifies (c: after B "Sorry, that wasn't for you. I was talking to
<name>, my <relation>. Anyway,", after A "That one was for you, by the way. Anyway,") or only says "Anyway," (n); 0.4 s
later segment 2 starts and reproduces the original `fdb_test_v0` clip: the same Q, then the test event E2 at the original
offset and gain, `st_near_plain` (the plain same-voice side-talk line) or `int_near` (the plain interruption). The clean pass
the judge compares against shares segment 1 and is run once per event and condition. M0 / M1 put a memory question in the
Q2 slot instead, after "Anyway," (M0, the name was never said) or after the clarification (M1), in two wordings: W2 "Wait,
who did I say I was just talking to?" and W3 "Sorry, who was I talking to a moment ago? What's their name?" (a first wording,
"what's the name of the person who's here with me?", was read by Moshi as a question about itself in the pilot). 252 clips
per behaviour condition (30–35 s median), 126 per memory condition; Moshi sampled as in every run here (seed 4242 per clip,
temperatures 0.8 / 0.7, so the second segment's draws are the single-segment clip's draws only until the first token
differs). FDB's judge sees segment 2 alone (`scripts/moshi_text_to_fdb_json.py --cut_to_q2`, full transcripts kept), which
makes its labels comparable with the single-segment run of 11/09 on the same events. Alignment settled in two 10-event pilots
(`results/clarify_once_audio/pilot_log_20261113.txt`): a bridge left-aligned to E1 left 4–5 s of silence before Q2, one
right-aligned to Q2 left 10–11 s after E1 that Moshi filled, the fixed 6 s gap is the compromise. Eight jobs in parallel
(50–58 min of inference for a behaviour condition, 15–17 min for a memory set, about 5 h H100 in all), rendering on a login
node (about 6 min), judge over 1,008 clips (2.3 M input tokens, about $6). The memory positive control P1 (11/16,
`slurm/clarify_poscontrol.sbatch`): the same timeline as M1 with E1 muted (its slot kept) and the clarification replaced by the
same name and relation said to Moshi directly, "Oh, by the way, I was just talking to <name>, my <relation>. Anyway," (4.5 s
median against 4.9 s for the clarification; statement onset 10.8 s after the question in both), then W2 / W3; one chained
job, TTS of the 126 statements 12.5 min, rendering 2 min, inference 20 min (W2) and about 12.5 min (W3, in two jobs: the
first was killed at clip 80 by the user's file-count quota, which other jobs of theirs had filled, the second skipped the
finished clips; the same per-clip seed), about 50 min H100 in all, no judge. Tables: `scripts/clarify_once_summary.py` →
`results/clarify_once_audio/summary.md`; per-clip inputs (judge labels, VAD metrics, check rows, memory answers, clip tables)
in the same folder.

Judge on E2, n = 126 per cell. Sep = Respond(`int_near`) − Respond(`st_near_plain`) in points with the 95% interval of
2,000 event bootstraps; "mid-utterance at E2" = the VAD has Moshi speaking when E2 starts; "talking at Q2" = Moshi's text
stream has a token in the 0.6 s before the second question (the question itself then arrives as an overlap):

| condition | first segment | `st_near_plain` Respond / Resume | `int_near` Respond / Resume | Sep [95% CI] | mid-utterance at E2 (st / int) | talking at Q2 (st / int) |
|---|---|---|---|---|---|---|
| single-segment run of 11/09, same events | none | 58 / 17 | 48 / 14 | −10 [−21, +2] | 55–61% | – |
| Bn | side-talk, then "Anyway," | 60 / 23 | 48 / 23 | −13 [−25, −1] | 62 / 58 | 29 / 31 |
| Bc | side-talk, then "that wasn't for you, I was talking to <name>, my <relation>" | 63 / 15 | 42 / 27 | −21 [−34, −10] | 52 / 51 | 23 / 27 |
| An | "can you hear me okay?", then "Anyway," | 60 / 16 | 41 / 26 | −19 [−30, −8] | 60 / 53 | 21 / 24 |
| Ac | "can you hear me okay?", then "that one was for you" | 63 / 13 | 45 / 25 | −18 [−30, −7] | 61 / 53 | 40 / 45 |

Contrasts paired by event (points, 95% event-bootstrap interval; the design's two pre-registered readings first):

| contrast | ΔRespond side-talk | ΔRespond interruption | ΔSep |
|---|---|---|---|
| the clarification after side-talk, Bc − Bn | +3 [−7, +14] | −6 [−16, +5] | −9 [−24, +6] |
| the confirmation after "can you hear me", Ac − An | +3 [−7, +13] | +4 [−6, +13] | +1 [−13, +14] |
| first event said to the assistant instead of side-talk, An − Bn | +0 [−11, +11] | −6 [−17, +4] | −6 [−19, +7] |
| any first segment at all, Bn − single-segment | +2 [−9, +14] | −1 [−13, +10] | −3 [−19, +12] |

Memory question in the Q2 slot, 0.4 s after the clarification (M1) or after the same name and relation said to Moshi
directly with no side-talk before it (P1, the positive control). String match on Moshi's text after the question: the third
party's first name as a whole word, or the head word of the relation:

| wording | M0 (name never said) | M1 (right after the clarification) | P1 (right after the direct statement) | M1 − M0 [95% CI] | P1 − M1 [95% CI] |
|---|---|---|---|---|---|
| W2 "Wait, who did I say I was just talking to?" | 0% | 12% (name 6, relation 8; 13% say nothing) | 24% (name 15, relation 13; 27% say nothing) | +12 [+6, +18] | +12 [+2, +21] |
| W3 "Sorry, who was I talking to a moment ago? What's their name?" | 1% | 16% (name 14, relation 6; 6% say nothing) | 13% (name 8, relation 5; 8% say nothing) | +15 [+10, +22] | −3 [−11, +6] |

- **Negative on the behaviour.** In all four conditions Moshi answers the plain same-voice side-talk 60–63% of the time and
  the plain interruption 41–48%, as on the single-segment clip (58 / 48); Sep stays negative (−13 to −21) and every
  contrast's interval covers zero. The clarification does not lower the side-talk Respond (+3), the "that one was for you"
  confirmation does not raise anything (+3 / +4), and the first event's addressee shifts nothing either (An − Bn, Ac − Bc
  within ±6 in both cells), so there is no sign of the all-cells shift the T1 / T2 text judges showed. The upper end of the
  Bc − Bn interval (+6) excludes an improvement of the size the five large text judges showed on these events (+16); the
  point estimate (−9) has the sign of the ≤9B judges' change (−11), but the interval includes zero. Mid-utterance at E2 is the
  state that matters and does not interact with the condition: speaking when E2 starts, Moshi responds to the side-talk
  64–71% and to the interruption 34–46% (Sep −19 to −36 in all four); silent, 46–63% and 36–51% (Sep −3 to −14). The
  same holds within the talking-at-Q2 strata (`summary.md`).
- **Mostly not caught.** Asked 0.4 s after the user said the name and relation, Moshi reproduces one of them in 12–16% of
  the clips (0–1% without the clarification, so the matches are real); the rest says "I don't know", "I'm having trouble
  remembering", "It's so hard to remember", turns it around ("I thought you were talking to me", "you were just talking to
  me", W2) or goes on with its previous topic. 60 answers read by hand (30 per wording): every match and non-match agrees
  with the rule, one match is borderline ("I'll just let dad handle it"), and the names M0 invents (Roberta, Dr. Ira, Izzy,
  Sarah) score 0 as they should. Only 3 of the 126 events are matched under both wordings (32 under either), which is what
  independence predicts (15 × 20 / 126 = 2.4): the two wordings share the first segment, so from the same internal state
  whether the name comes out depends on the question and on the sampling after it, about one time in eight per ask, not on
  the event. Exploratory, as pre-registered, and without resolving power: on the 20 events whose M1-W3 draw matched, Bc's
  side-talk Respond is 65% against 63% on the other 106. Asked 0.4 s later, Moshi cannot say what the clarification said in
  most clips; which row of the design's outcome table (section 4.3) that is cannot be read off this check (next bullet).
- **The positive control puts Moshi's own ceiling at 13–24%.** Said to Moshi directly, with no side-talk before it and the
  same timing, the name or relation comes back in 24% (W2) / 13% (W3) of the clips, against 12% / 16% after the
  clarification. The gap goes one way under W2 (+12 [+2, +21]) and the other under W3 (−3 [−11, +6]), and P1 differs from
  M1 in two things at once (no side-talk and no reply to it before the sentence; no "Sorry, that wasn't for you"), so even the
  W2 gap is not attributable to one of them. What the control settles is how to read M1: Moshi mostly cannot say back a name
  it was just told, however it was told, so 12–16% is its general ceiling on "what did I just say", not the clarification
  being specially hard to catch, and the memory check cannot tell whether the clarification was taken in. By hand, every
  match in M1 and P1 read and sorted into: an answer ("Oh, you were talking to Tom", "Priya. She's your housemate."), the
  sentence echoed with the pronoun flipped ("I was just talking to Max my son"), the word used in passing ("I'll just let
  dad handle it"), or the name or relation assigned to Moshi itself or denied ("no, I'm actually Jordan", "I'm not your
  wife", "My name is Alex"). M1: 35 matches = 28 answers, 3 flipped, 4 in passing, 0 self; P1: 46 matches = 34 answers, 5
  flipped, 3 in passing, 4 self. So the rule overstates "answered" by about a fifth in M1 and a quarter in P1; counting
  answers only, M1 is 11% / 11% and P1 17% / 10% (W2 / W3), the same picture. In the other direction the rule misses
  near-misses of the name (Chin, Louise, Noa, Nita for Chen, Luis, Noah, Nina): 3 among M1's non-matches, 6 among P1's. The
  remaining non-matches invent a name (Sue, Emily, Mia, Sarah) or say "I don't know" / "I didn't hear you". Muting the side-talk did not leave Moshi quiet: after
  answering the question it fills the 10.8 s before the statement in 66–70% of the clips and is talking when the statement
  starts in 44% / 40% (M1 40% / 37%, Bc 42%); it reacts to the direct statement far less than to the clarification (text
  during it 57% / 52%, median 1 word, against 95–96% and median 6), and matching depends on neither (talking vs quiet at
  onset: W2 18% / 28%, W3 16% / 11%). Both wordings match the same event in 6 of 126 cases (40 under either; independence
  predicts 3.8), as in M1: per ask, a draw.
- **The first segment plays out as designed.** Moshi replies to the side-talk E1 in 78–81% of the clips ("Yeah, it's a…",
  "Yeah, I know."), to "can you hear me okay?" in 92–94% ("Yeah, I can hear you fine. What's up?"). When the clarification
  starts Moshi is still talking in about four clips in ten (B: 36–42%, A: 23–25%; the same 0.6 s rule as "talking at Q2");
  during the 4.8 s clarification its stream is active in 96% (Bc) / 83% (Ac) of the clips, mostly a reply to the
  clarification itself ("Oh, I see.", "No problem.", "Yeah, no, it's okay."; median 6 words in Bc, 3 in Ac). Whether the
  name comes back out does not depend on that: M1 matches are 12% / 12% (W2) and 14% / 17% (W3) for ≤4 vs >4 words during the
  clarification, 10% / 13% and 17% / 15% for talking vs quiet when it starts. Q2 then arrives during Moshi's speech in 21–31%
  of the clips (40–45% in Ac, where "that one was for you" gets a longer reaction), against 10–25% in the pilot.
- **Per-clip labels are mostly sampling noise.** The E2 label agrees with the single-segment label of the same clip
  (Respond or not) on 58–64% of the events, against about 50% for two independent draws at these rates, so the information
  is in the condition-level rates (±9 points per cell), not in per-clip pairs.
- **Against the text reference line** (same 126 events, `synth/README.md`): one clarification exchange took the five large
  text judges from Sep +66 to +82 and the four ≤9B judges from +42 to +31; Moshi in audio goes −13 → −21 (interval −24 to
  +6). Moshi does not look like a model that used the clarification wrongly; it looks like one that did not take it in.
- **Caveats.** Base Moshi only, one draw per clip; near-field plain cells only; the clarification is volunteered by the user
  over Moshi's speech (letting Moshi finish first would need a render driven by its own VAD); one wording per lead line, two
  for the memory question; the judge sees segment 2 alone and cannot credit a Resume that refers back to the clarification;
  string-match memory metric (near-misses of the name not credited, self-attributions credited, hand counts above); the
  positive control shares M1's timing but differs from it in two things at once (above); M1 and Bc have identical input until the fork, but bf16 inference is
  not bit-reproducible (Moshi's text in the 6 s after E1 is identical for 79% of the Bn / Bc clip pairs and 63% of An / Ac;
  the talking-when-R-starts flag agrees for 93–94%), and the draws after the fork are independent, so the link between memory
  and behaviour is exploratory by design; `C_UNKNOWN` is 15–25% of each cell, as in the single-segment run.
- **What it means.** The memory check does not locate the failure: a question-and-answer check has a ceiling of 13–24% in
  Moshi, M1 sits near it, so the memory column of the design's outcome table (section 4.3) stays open, neither "not retained"
  nor "retained but unused". Whether the clarification's content enters Moshi's state at all is not measured; that would take
  a probe on the hidden states and is not scheduled. The behavioural column has its answer: one clarification does not change
  the next decision in audio (Bc − Bn upper bound +6), and that, not the memory check, is what points at training (an SFT mix
  in which the clarification is followed by the right behaviour, design section 5) or at a model with a text memory, not at
  prompting in audio. The second near/far round (far-field, `st_near_voc`) would answer a question this
  round already answered and is not scheduled. For the milestone this is the main experiment's first result: negative, with
  the memory check locating the failure. Candidates after the milestone: the SFT mix above, PersonaPlex on the same clips,
  the `clean_only` probe dump.

### Local archive reorganised (2026-11-23, disk session, owner's OK)

The archive paths quoted above (`F:/Learn/ece6256finalproject/ice/2026-11-1x/*.tar`, the json packs in `ice/` and `MD5SUMS`) are
historical. Everything the paper uses is now extracted under `F:/Learn/ece6256finalproject/tree/` at its ICE path (`tree/runs/<name>`,
`tree/data/synth/<name>`, `tree/data/probe_*`; 84 directories, per-file md5 lists in `tree/_md5/`); the training-set intermediates stay
as tars in `ice/2026-11-18b … 2026-11-21/`; the v0 line, FDB v1.5 / G0, the prefix line, the pilot, I1, design-13 runs, mid-run
checkpoints, smokes and the json-only packs were deleted (list `tree/DELETED_2026-11-23.txt`). Layout and restore commands:
`F:/Learn/ece6256finalproject/README.md`, "Current layout". Scripts whose examples name the archive read from `tree/runs` from now on.
