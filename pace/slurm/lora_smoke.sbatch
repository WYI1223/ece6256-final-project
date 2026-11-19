#!/bin/bash
# LoRA smoke test: 10 steps of moshi-finetune on Moshiko-7B, one H100, PACE-ICE.
# Submit from the logs dir so the Slurm output (lora_smoke_<jobid>.out) lands there:
#   cd ~/scratch/ece6256/logs && sbatch ~/scratch/ece6256/pace/slurm/lora_smoke.sbatch
# Needs setup_env.sh and download_assets.sh to have finished first.
# 2026-11-08 run (job 6878771): 56 s wall on one H100, peak 22.8 GB, adapter checkpoint 737 MB.
#SBATCH -J wyi-fd-lora_smoke
#SBATCH -o lora_smoke_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 01:00:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
# HF_HUB_OFFLINE: the weights were pre-downloaded by download_assets.sh; fail fast instead of hitting the network.
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" TOKENIZERS_PARALLELISM=false
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
    [ -r "$f" ] && source "$f" && break
  done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"

echo "== node: $(hostname)  job: $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

RUN="$W/runs/lora_smoke_${SLURM_JOB_ID}"
CFG="$W/configs/lora_smoke_${SLURM_JOB_ID}.yaml"
sed "s#__W__#$W#g; s#__RUN__#$RUN#g" "$W/pace/configs/lora_smoke.template.yaml" > "$CFG"
echo "== config: $CFG"; cat "$CFG"

cd "$W/moshi-finetune"
echo "== moshi-finetune @ $(git rev-parse --short HEAD)"
START=$(date +%s)
torchrun --nproc-per-node 1 --master_port $((20000 + RANDOM % 20000)) -m train "$CFG"
echo "== train wall time: $(( $(date +%s) - START )) s"

echo "== run dir =="
find "$RUN" -maxdepth 3 | head -40
du -sh "$RUN"
nvidia-smi --query-gpu=memory.used --format=csv
echo SMOKE_DONE
