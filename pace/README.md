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

**Training-data format** (from the DailyTalkContiguous samples): stereo wav, Moshi on the left channel, user on the right, plus `<name>.json` next to it with a single key `alignments`: a list of `[word, [start_s, end_s], "SPEAKER_MAIN"]`. Only Moshi's own words are transcribed (all 299 words in the 8 samples carry `SPEAKER_MAIN`); the user channel is audio only. So the side-talk synthesis pipeline needs word timestamps for the Moshi channel only, which TTS alignment or `annotate.py` (whisper_timestamped) can produce; the user-channel side-talk and interruptions need no transcript.
