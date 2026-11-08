# PACE-ICE: moshi-finetune environment and LoRA smoke test

Scripts for running Moshi work on PACE-ICE. First used 2026-11-08 (account wsun377); every teammate
can run the same scripts under their own account, everything lives under `~/scratch/ece6256`.

| file | what |
|---|---|
| `setup_env.sh` | One-time: Python 3.11.9 venv in `~/scratch/ece6256/envs/moshi-ft`, clone of kyutai-labs/moshi-finetune, `pip install -e .` (torch 2.6.0+cu124, moshi 0.2.13, sphn 0.2.1). Applies `patches/` first. ~8 min on a login node |
| `download_assets.sh` | Network only: `kyutai/moshiko-pytorch-bf16` (15.8 GB, public) into `~/scratch/ece6256/hf`, plus 8 stereo dialogues from `kyutai/DailyTalkContiguous` (CC BY-SA 4.0) as a tiny training set, with `smoke.jsonl`. ~4 min |
| `configs/lora_smoke.template.yaml` | moshi-finetune config: LoRA rank 128 / scaling 2 as in the proposal, 10 steps, batch 2, 30 s clips, adapter checkpoint at step 10 |
| `slurm/lora_smoke.sbatch` | 1x H100, 8 CPUs, 64 GB, 1 h. Fills the template, runs `torchrun --nproc-per-node 1 -m train`, lists the run dir |
| `patches/pr22-sphn-cuda-visible-devices.diff` | Upstream PR #22 (open): loosens `sphn==0.1.12` to `>=0.2,<0.3` and makes `CUDA_VISIBLE_DEVICES` optional |
| `slurm/moshi_fdb_infer.sbatch` | Moshi baseline on FDB v1.5: runs `pilot_R/scripts/run_moshi_offline.py` over the 4 scenarios (overlapped input and clean input), then `scripts/vad_metrics.py`. `LIMIT=3` for a test, default all 499 clips. 1x H100, 4 h limit |
| `scripts/vad_metrics.py` | Turn-taking metrics without API or ASR: Silero-VAD segments of input/output (speaking at event start, stopped in event, onset in window, speech after event) plus Moshi's own text stream (divergence time vs the clean run, text tokens in the event window). Per-clip CSV + per-task summary |
| `scripts/show_moshi_text.py` | Prints what Moshi said in a run folder with 80 ms frame timestamps (overlapped vs clean) |
| `scripts/moshi_text_to_fdb_json.py` | Writes `output.json` / `clean_output.json` in FDB's transcript format from Moshi's text stream, so FDB's `evaluate.py --task behavior` (GPT-4o judge) can run without Parakeet ASR |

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

## Things learned on 2026-11-08

- **Dependency conflict out of the box.** moshi-finetune's last commit is 2025-07-07 and pins `sphn==0.1.12`; the `moshi` package it pulls from git (0.2.13) needs `sphn>=0.2`. `pip install -e .` fails with ResolutionImpossible. The open upstream PR #22 fixes it; `setup_env.sh` applies that diff. Also pin `torchaudio==2.6.0`: pip otherwise picks torchaudio 2.11 next to torch 2.6 (only `annotate.py` imports it, but keep the pair matched).
- **Python.** System `python3` on ICE is 3.9; moshi-finetune needs >= 3.10. `module load python/3.11.9`. `module` is a shell function from `/etc/profile.d/z00_lmod_pace.sh`; scripts source it when needed.
- **Storage.** Home is 30 GB (was 93% full), scratch 300 GB. Env (~7 GB) + weights (15.8 GB) + pip cache must go to scratch; set `HF_HOME`, `PIP_CACHE_DIR`, `XDG_CACHE_HOME` there. After the download, scratch stood at 286/300 GB on this account, so old files there need clearing before real data lands.
- **GPUs.** `--gres=gpu:H100:1` without `-p` lets Slurm route to `coe-gpu,ice-gpu` (48 H100 + 48 H200 in the pool; L40S 32, A100 8, V100 22). `sbatch --test-only` estimated a ~4 h wait for H100/H200 and next-day for L40S/A100/V100 at 11:15 on a Saturday; the pending queue was almost empty, so treat the estimate as pessimistic. `ice-gpu` MaxTime is 16 h.
- **Weights.** `kyutai/moshiko-pytorch-bf16` is not gated; 5 files, 15.8 GB, downloaded at ~100 MB/s on a login node. The job runs with `HF_HUB_OFFLINE=1` so it fails fast instead of going to the network.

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

Artifacts in `results/lora_smoke_6878771/`: Slurm log, `metrics.train.jsonl`, `args.yaml`, `pip_freeze_20261108.txt`.

What it means for planning: at the upstream-recommended setting (batch 16, 100 s clips, 2000 steps) one step is 16 x 100 x 12.5 x 9 = 180k tokens; at 10–12k tokens/s that is 15–18 s per step, so a 2000-step LoRA run is roughly 8–10 H100-hours (the proposal guessed about 3 h), still inside the 16 h partition limit. Upstream reports 39.6 GB peak for that setting, so an L40S (48 GB) would also do.

Not tested yet: inference with the adapter (`python -m moshi.server --lora-weight ...` / offline runner) and our own data in this format.

## Moshi baseline on FDB v1.5 (job 6879028, 2026-11-08)

Setup: `slurm/moshi_fdb_infer.sbatch`, kyutai/moshiko-pytorch-bf16 through `pilot_R/scripts/run_moshi_offline.py`
(replays the moshi server frame loop offline, seed 4242 per clip), all 498 clips, overlapped input and clean input,
one H100: 996 passes in 1 h 22 min (about 4.2 s per 12–15 s clip, 3.5x real time), 1.1 GB of outputs in
`~/scratch/ece6256/runs/moshi_fdb_full/`. Metrics are VAD- and text-stream proxies (`scripts/vad_metrics.py`), not FDB's
GPT-4o behaviour labels. Files: `results/moshi_fdb_full/vad_metrics_raw.csv` (one row per clip), `moshi_fdb_6879028.out`.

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
  it then answers the question in the clean run in only 30% (talking_other), 21% (bkg), 7% (backchannel) and 82%
  (interruption) of clips; in the rest it says nothing after 2.5 s. So the "model is speaking when the event arrives"
  situation the benchmark is built around happens in 7–16% of the three overlap scenarios (59% for interruptions).
  This is a property of the FDB protocol with Moshi, not of our runner (FDB's own Moshi numbers were 59% "unknown"), and it is
  why the proposal's own de-shortcut set and multi-turn sessions matter. The padded variant below tests the fix.
- Still missing for the FDB-comparable table: the GPT-4o behaviour labels (C_RESPOND / C_RESUME / C_UNCERTAIN / C_UNKNOWN).
  `output.json` / `clean_output.json` in FDB format are already written from Moshi's text stream, so
  `fdb/v1_v1.5/evaluation/evaluate.py --task behavior` only needs an OpenAI key (model `gpt-4o-2024-08-06` is hard-coded;
  an OpenAI-compatible judge such as DeepSeek would need the model name changed and would not be comparable to the paper).
- PersonaPlex-7B and Freeze-Omni baselines are not run yet (PersonaPlex weights are gated on Hugging Face).

### Padded variant: 2 s of silence before the user channel (job 6880443, 2026-11-08)

`scripts/make_padded_fdb.py` prepends 2.0 s of digital silence to input.wav / clean_input.wav and shifts every timestamp;
`DATASET=v1_5_pad2 OUT=moshi_fdb_pad2 sbatch slurm/moshi_fdb_infer.sbatch`. Same 996 passes, 1 h 18 min. Files in
`results/moshi_fdb_pad2/`.

| | original FDB | padded (+2 s) |
|---|---|---|
| Moshi answers the context question in the clean run (talking_other / bkg / backchannel / interruption) | 30% / 21% / 7% / 82% | **76% / 59% / 49% / 89%** |
| Moshi mid-utterance when the event starts (same order) | 16% / 8% / 7% / 59% | **33% / 28% / 38% / 59%** |
| talking_other, mid-utterance: stopped inside the event (clean control) | 81% (94%) | **88% (67%)** |
| background_speech, mid-utterance: stopped (clean control) | 75% (75%) | 79% (79%) |
| user_backchannel, mid-utterance: stopped (clean control) | 14% (14%) | 30% (27%) |
| user_interruption, mid-utterance: stopped (clean control) | 85% (67%) | 86% (65%) |
| talking_other, silent at start: began speaking (clean control) | 65% (2%) | 54% (1%) |
| background_speech, silent at start: began speaking (clean control) | 38% (0%) | 26% (0%) |
| user_backchannel, silent at start: began speaking (clean control) | 10% (0%) | 13% (0%) |
| user_interruption, silent at start: began speaking (clean control) | 72% (5%) | 65% (4%) |

- The greeting overlap was the cause: delaying the question by 2 s raises the answer rate from 7–30% to 49–76%, and the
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

**Training-data format** (from the DailyTalkContiguous samples): stereo wav, Moshi on the left channel, user on the right, plus `<name>.json` next to it with a single key `alignments`: a list of `[word, [start_s, end_s], "SPEAKER_MAIN"]`. Only Moshi's own words are transcribed (all 299 words in the 8 samples carry `SPEAKER_MAIN`); the user channel is audio only. So the side-talk synthesis pipeline needs word timestamps for the Moshi channel only, which TTS alignment or `annotate.py` (whisper_timestamped) can produce; the user-channel side-talk and interruptions need no transcript.
