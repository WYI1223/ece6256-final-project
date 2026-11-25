#!/bin/bash
# Moshi (kyutai/moshiko-pytorch-bf16) offline inference over Full-Duplex-Bench v1.5, one H100.
# Produces output.wav (overlapped input) and clean_output.wav (clean input) per clip, then VAD-based
# timing metrics. No API key needed. Submit from the logs dir:
#   cd ~/scratch/ece6256/logs && LIMIT=3 sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch   # smoke
#   cd ~/scratch/ece6256/logs && sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch           # all 499 clips
# Env vars: LIMIT (clips per task, 0 = all), TASKS, COND (raw|clean|both), OUT (run dir name),
#           DATASET (subdir of data/fdb_v1_5: v1_5 = original, v1_5_pad2 = 2 s silence prepended, see scripts/make_padded_fdb.py).
#   e.g. DATASET=v1_5_pad2 OUT=moshi_fdb_pad2 sbatch ~/scratch/ece6256/pace/slurm/moshi_fdb_infer.sbatch
#           LORA (a moshi-finetune <checkpoint>/consolidated dir: lora.safetensors + config.json) to run Moshi with an adapter
#           DATA (full path; overrides DATASET) for a synth/ FDB-format set, with TASKS set to its arm names, e.g.
#   DATA=$W/data/synth/fdb_test_v0 TASKS="st_far_voc st_far_plain st_far_neutral st_near_voc st_near_plain ov_far_plain ov_far_voc bkg_other_far bkg_libri_far int_near int_near_voc int_far" OUT=moshi_synth_test_v0 sbatch ...
#           TAG_IDS (e.g. 1019,850) records the decision-tag probabilities every step (readings only; the adapters that write the tag do so on their own)
#           KEEP_WAV=0 deletes every wav under raw/ once the metrics are written (the input copies and Moshi's output
#           audio, 2.2 GB per test-set run); the json files the judge and summarize_runs.py read stay.
#SBATCH -J wyi-fd-moshi_fdb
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
LORA=${LORA:-}
LORA_ARGS=""
TAG_ARGS=""
[ -n "${TAG_IDS:-}" ] && TAG_ARGS="--tag_ids $TAG_IDS"   # decision-tag readings (design section 20): P(me) / P(other) every step, as the six-arm evaluations; no behaviour change
if [ -n "$LORA" ]; then
  [ -f "$LORA/lora.safetensors" ] && [ -f "$LORA/config.json" ] || { echo "LORA=$LORA has no lora.safetensors + config.json" >&2; exit 1; }
  LORA_ARGS="--lora_weight $LORA/lora.safetensors --config_path $LORA/config.json"
fi
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"

echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  LIMIT=$LIMIT COND=$COND DATASET=$DATASET LORA=${LORA:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
DATA=${DATA:-"$W/data/fdb_v1_5/$DATASET"}   # DATA overrides DATASET, e.g. a synth/ FDB-format set
RUN="$W/runs/$OUT"
mkdir -p "$RUN"
cd "$W/pilot_R/scripts"
START=$(date +%s)
if [ "$COND" = raw ] || [ "$COND" = both ]; then
  python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $TASKS --prefix "" --limit "$LIMIT" $LORA_ARGS $TAG_ARGS
fi
if [ "$COND" = clean ] || [ "$COND" = both ]; then
  python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $TASKS --prefix clean_ --limit "$LIMIT" $LORA_ARGS $TAG_ARGS
fi
echo "== inference wall time: $(( $(date +%s) - START )) s"

echo "== FDB-format transcripts from Moshi's text stream =="
python -I "$W/pace/scripts/moshi_text_to_fdb_json.py" "$RUN/raw" --tasks $TASKS
echo "== VAD timing metrics =="
python -I "$W/pace/scripts/vad_metrics.py" --run_root "$RUN/raw" --tasks $TASKS --out "$RUN/vad_metrics_raw.csv" --quiet
if [ "${KEEP_WAV:-1}" = "0" ]; then
  n=$(find "$RUN/raw" -name '*.wav' -type f -print -delete | wc -l)
  echo "== KEEP_WAV=0: deleted $n wav files under $RUN/raw (metrics CSV and json kept)"
fi
echo "== done: $(date)"
du -sh "$RUN"
echo INFER_DONE
