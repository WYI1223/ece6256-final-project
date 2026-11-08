#!/bin/bash
# Moshi (kyutai/moshiko-pytorch-bf16) offline inference over Full-Duplex-Bench v1.5, one H100.
# Produces output.wav (overlapped input) and clean_output.wav (clean input) per clip, then VAD-based
# timing metrics. No API key needed. Submit from the logs dir:
#   cd ~/scratch/ece6256/logs && LIMIT=3 sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch   # smoke
#   cd ~/scratch/ece6256/logs && sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch           # all 499 clips
# Env vars: LIMIT (clips per task, 0 = all), TASKS, COND (raw|clean|both), OUT (run dir name),
#           DATASET (subdir of data/fdb_v1_5: v1_5 = original, v1_5_pad2 = 2 s silence prepended, see scripts/make_padded_fdb.py).
#   e.g. DATASET=v1_5_pad2 OUT=moshi_fdb_pad2 sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch
#SBATCH -J moshi_fdb
#SBATCH -o moshi_fdb_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
LIMIT=${LIMIT:-0}
TASKS=${TASKS:-"talking_to_other background_speech user_backchannel user_interruption"}
COND=${COND:-both}
OUT=${OUT:-moshi_fdb}
DATASET=${DATASET:-v1_5}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"

echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  LIMIT=$LIMIT COND=$COND DATASET=$DATASET"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
DATA="$W/data/fdb_v1_5/$DATASET"
RUN="$W/runs/$OUT"
mkdir -p "$RUN"
cd "$W/pilot_R/scripts"
START=$(date +%s)
if [ "$COND" = raw ] || [ "$COND" = both ]; then
  python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $TASKS --prefix "" --limit "$LIMIT"
fi
if [ "$COND" = clean ] || [ "$COND" = both ]; then
  python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $TASKS --prefix clean_ --limit "$LIMIT"
fi
echo "== inference wall time: $(( $(date +%s) - START )) s"

echo "== FDB-format transcripts from Moshi's text stream =="
python -I "$W/pace/scripts/moshi_text_to_fdb_json.py" "$RUN/raw" --tasks $TASKS
echo "== VAD timing metrics =="
python -I "$W/pace/scripts/vad_metrics.py" --run_root "$RUN/raw" --tasks $TASKS --out "$RUN/vad_metrics_raw.csv" --quiet
echo "== done: $(date)"
du -sh "$RUN"
echo INFER_DONE
