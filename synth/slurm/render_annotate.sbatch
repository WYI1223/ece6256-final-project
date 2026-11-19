#!/bin/bash
#SBATCH -J wyi-fd-synth_render
#SBATCH -o synth_render_%j.out
#SBATCH --gres=gpu:H100:1
#SBATCH -N 1 -n 1 --cpus-per-task=8 --mem=48G
#SBATCH -t 6:00:00
# Steps 4-5 of the side-talk synthesis pipeline: render clips, then (train format) word-align the assistant
# channel with moshi-finetune's annotate.py (whisper-timestamped, medium) and run the TTS quality check.
# Submit from $W/logs, e.g.
#   sbatch --export=ALL,FORMAT=train,MIX=both,EVENTS=$W/synth/events/val_v0.jsonl,TTS=$W/data/synth/tts_val_v0/manifest.jsonl,OUT=$W/data/synth/train_both_v0 $W/synth/slurm/render_annotate.sbatch
#   sbatch --export=ALL,FORMAT=fdb,MIX=all,MAX_PER_ARM=100,EVENTS=$W/synth/events/test_v0.jsonl,TTS=$W/data/synth/tts_test_v0/manifest.jsonl,OUT=$W/data/synth/fdb_test_v0 $W/synth/slurm/render_annotate.sbatch
# Optional: LIMIT (first N events), INDEX, CHECK_TTS=0 to skip the quality check, ANNOTATE=0 to skip alignment.
set -euo pipefail
source /etc/profile.d/z00_lmod_pace.sh
module load python/3.11.9
W=$HOME/scratch/ece6256
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
source $W/envs/moshi-ft/bin/activate
FORMAT=${FORMAT:?train or fdb}
MIX=${MIX:-both}
EVENTS=${EVENTS:?events jsonl}
TTS=${TTS:?tts manifest.jsonl}
OUT=${OUT:?output dir}
INDEX=${INDEX:-"$W/data/behavior_sd/index/test.jsonl $W/data/behavior_sd/index/validation.jsonl"}
LIBRI=$W/data/librispeech/LibriSpeech/dev-clean
EXTRA=""
[ -n "${LIMIT:-}" ] && EXTRA="$EXTRA --limit $LIMIT"
[ -n "${MAX_PER_ARM:-}" ] && EXTRA="$EXTRA --max_per_arm $MAX_PER_ARM"
echo "== $(date) node $(hostname); $FORMAT/$MIX; events $EVENTS; tts $TTS -> $OUT ($EXTRA)"
t0=$(date +%s)
python -I $W/synth/scripts/render_set.py --format "$FORMAT" --mix "$MIX" --events "$EVENTS" --index $INDEX \
    --tts "$TTS" --libri "$LIBRI" --out "$OUT" --seed ${SEED:-0} $EXTRA
echo "== render wall $(( $(date +%s) - t0 )) s"

if [ "$FORMAT" = "train" ] && [ "${ANNOTATE:-1}" = "1" ]; then
  t1=$(date +%s)
  # whisper medium weights go to ~/.cache/whisper (home, not scratch); first run downloads 1.5 GB
  unset HF_HUB_OFFLINE
  cd $W/moshi-finetune && python annotate.py "$OUT/train.jsonl" --local --whisper_model medium
  # find, not ls|grep: with `set -eo pipefail` an empty glob or a zero grep count would kill the job here
  n_json=$(find "$OUT/data_stereo" -name "*.json" ! -name "*.ref.json" | wc -l)
  n_err=$(find "$OUT/data_stereo" -name "*.json.err" | wc -l)
  echo "== annotate wall $(( $(date +%s) - t1 )) s: $n_json alignment files, $n_err errors"
fi

if [ "${CHECK_TTS:-1}" = "1" ] && [ ! -f "$(dirname "$TTS")/check.json" ]; then
  t2=$(date +%s)
  python -I $W/synth/scripts/check_tts.py --manifest "$TTS" --out "$(dirname "$TTS")/check" \
      --ecapa_savedir $W/runs/g0/ecapa --whisper_model base.en
  echo "== check_tts wall $(( $(date +%s) - t2 )) s"
fi
echo "== total wall $(( $(date +%s) - t0 )) s"
echo RENDER_JOB_DONE
