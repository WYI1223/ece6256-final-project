#!/bin/bash
# Moshi over one condition of the two-segment "clarify once" set (design/clarify_once.md section 4), one H100.
#   cd $W/logs && COND=Bc sbatch $W/pace/slurm/moshi_clarify_audio.sbatch
#   cd $W/logs && COND=M1 sbatch ...          # memory check: the overlapped pass only, then scripts/memory_check.py
#   (P1, the memory positive control, takes the same branch; slurm/clarify_poscontrol.sbatch chains its TTS, render and both wordings)
# Env: COND (Bn | Bc | An | Ac | M0 | M1 | P1), DATA (default $W/data/synth/fdb2_test_v0, the render_set.py --format fdb2 output),
#      OUT (default moshi_clarify_<COND>), LORA (<ckpt>/consolidated, optional), LIMIT (clips per task, pilot), KEEP_WAV (0).
# Behaviour conditions: the overlapped pass over the arms and over clean/ (the shared clean clip of each event), the clean
# outputs linked into every arm dir, transcripts cut to the second question for the judge (full ones kept), VAD metrics.
#SBATCH -J wyi-fd-moshi_clar
#SBATCH -o moshi_clar_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 02:30:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
COND=${COND:?COND=Bn|Bc|An|Ac|M0|M1|P1}
DATA=${DATA:-$W/data/synth/fdb2_test_v0}
OUT=${OUT:-moshi_clarify_$COND}
LORA=${LORA:-}
LIMIT=${LIMIT:-0}
ARMS="st_near_plain int_near"
LORA_ARGS=""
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
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  COND=$COND DATA=$DATA OUT=$OUT LORA=${LORA:-none} LIMIT=$LIMIT"
echo "== inodes used: $(lfs quota -u $USER /storage/ice1 | tail -1 | awk '{print $6}')"
RUN="$W/runs/$OUT"
mkdir -p "$RUN"
cd "$W/pilot_R/scripts"
START=$(date +%s)
case "$COND" in
  M0|M1|P1)
    python -I run_moshi_offline.py --data_root "$DATA/$COND" --out_root "$RUN/raw" --tasks mem --prefix "" --limit "$LIMIT" $LORA_ARGS
    echo "== inference wall time: $(( $(date +%s) - START )) s"
    python -I "$W/pace/scripts/memory_check.py" --run_root "$RUN/raw" --out "$RUN/memory_$COND.csv" --show 8
    ;;
  *)
    python -I run_moshi_offline.py --data_root "$DATA/$COND" --out_root "$RUN/raw" --tasks $ARMS clean --prefix "" --limit "$LIMIT" $LORA_ARGS
    echo "== inference wall time: $(( $(date +%s) - START )) s"
    echo "== linking the shared clean outputs into the arm dirs =="
    for arm in $ARMS; do
      for d in "$RUN/raw/$arm"/*/; do
        n=$(basename "$d")
        [ -f "$RUN/raw/clean/$n/output.wav" ] || continue
        ln -sfn "../../clean/$n/output.wav" "$d/clean_output.wav"
        ln -sfn "../../clean/$n/output_text.json" "$d/clean_output_text.json"
      done
    done
    echo "== transcripts (cut to the second question for the judge; full ones kept) =="
    python -I "$W/pace/scripts/moshi_text_to_fdb_json.py" "$RUN/raw" --tasks $ARMS --cut_to_q2
    echo "== VAD timing metrics on E2 =="
    python -I "$W/pace/scripts/vad_metrics.py" --run_root "$RUN/raw" --tasks $ARMS --out "$RUN/vad_metrics_raw.csv" --quiet
    ;;
esac
if [ "${KEEP_WAV:-0}" = "0" ]; then
  n=$(find "$RUN/raw" -name '*.wav' -type f -print -delete | wc -l)
  echo "== KEEP_WAV=0: deleted $n wav files under $RUN/raw"
fi
echo "== done: $(date)"
du -sh "$RUN"
echo CLARIFY_DONE
