#!/bin/bash
# Moshi + G0 identity gate on Full-Duplex-Bench v1.5, one H100.
# 1. gate the user channel (input.wav and clean_input.wav) with the ECAPA window gate (pace/scripts/g0_gate_fdb.py)
# 2. run Moshi on the gated overlapped input and on the gated clean input (control)
# 3. FDB-format transcripts + VAD timing metrics, same as moshi_fdb_infer.sbatch
# Needs speechbrain in the env and speechbrain/spkrec-ecapa-voxceleb in $W/hf (see pace/README.md).
# Submit from the logs dir:
#   cd ~/scratch/ece6256/logs && DATASET=v1_5_pad2 OUT=moshi_fdb_g0_pad2 sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_g0.sbatch
#   cd ~/scratch/ece6256/logs && DATASET=v1_5      OUT=moshi_fdb_g0      sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_g0.sbatch
# Env vars: LIMIT (clips per task, 0 = all), TASKS, OUT, DATASET, WIN (gate window s), CTX, THR (auto | float).
#SBATCH -J wyi-fd-moshi_g0
#SBATCH -o moshi_g0_%j.out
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
OUT=${OUT:-moshi_fdb_g0}
DATASET=${DATASET:-v1_5}
WIN=${WIN:-0.5}
CTX=${CTX:-0.0}
THR=${THR:-auto}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"

echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  LIMIT=$LIMIT DATASET=$DATASET WIN=$WIN CTX=$CTX THR=$THR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
DATA="$W/data/fdb_v1_5/$DATASET"
RUN="$W/runs/$OUT"
GATE="$W/runs/g0/${DATASET}_win${WIN}_ctx${CTX}"
mkdir -p "$RUN"

echo "== G0 gate -> $GATE =="
START=$(date +%s)
python -I "$W/pace/scripts/g0_gate_fdb.py" --data_root "$DATA" --out "$GATE" --savedir "$W/runs/g0/ecapa" \
    --tasks $TASKS --win "$WIN" --ctx "$CTX" --thr "$THR" --limit "$LIMIT"
echo "== gate wall time: $(( $(date +%s) - START )) s"

cd "$W/pilot_R/scripts"
START=$(date +%s)
python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $TASKS --prefix "" --limit "$LIMIT" \
    --input_override "$GATE/wavs"
python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $TASKS --prefix clean_ --limit "$LIMIT" \
    --clean_input_override "$GATE/clean_wavs"
echo "== inference wall time: $(( $(date +%s) - START )) s"

echo "== FDB-format transcripts from Moshi's text stream =="
python -I "$W/pace/scripts/moshi_text_to_fdb_json.py" "$RUN/raw" --tasks $TASKS
echo "== VAD timing metrics =="
python -I "$W/pace/scripts/vad_metrics.py" --run_root "$RUN/raw" --tasks $TASKS --out "$RUN/vad_metrics_raw.csv" --quiet
cp "$GATE/summary.json" "$RUN/g0_gate_summary.json"
echo "== done: $(date)"
du -sh "$RUN" "$GATE"
echo INFER_DONE
