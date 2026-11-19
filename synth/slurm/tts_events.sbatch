#!/bin/bash
#SBATCH -J wyi-fd-tts_events
#SBATCH -o tts_events_%j.out
#SBATCH --gres=gpu:H100:1
#SBATCH -N 1 -n 1 --cpus-per-task=4 --mem=32G
#SBATCH -t 4:00:00
# Step 3 of the side-talk synthesis pipeline: Chatterbox voice-cloned rendering of the event lines.
# Submit from $W/logs:  sbatch --export=ALL,EVENTS=$W/synth/events/val_v0.jsonl,OUT=$W/data/synth/tts_val_v0 $W/synth/slurm/tts_events.sbatch
# Optional env: LIMIT (first N events), INDEX (default: both index files), NO_OTHER=1 (skip other-voice renders), SEED (0),
#               LEAD=1 (render the lead-in lines of design/clarify_once.md section 4 instead; appends to the same manifest)
set -euo pipefail
source /etc/profile.d/z00_lmod_pace.sh
module load python/3.11.9
W=$HOME/scratch/ece6256
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
source $W/envs/chatterbox/bin/activate
EVENTS=${EVENTS:?set EVENTS=path to events jsonl}
OUT=${OUT:?set OUT=output dir}
INDEX=${INDEX:-"$W/data/behavior_sd/index/test.jsonl $W/data/behavior_sd/index/validation.jsonl"}
EXTRA=""
[ -n "${LIMIT:-}" ] && EXTRA="$EXTRA --limit $LIMIT"
[ -n "${NO_OTHER:-}" ] && EXTRA="$EXTRA --no_other"
[ -n "${LEAD:-}" ] && EXTRA="$EXTRA --lead"            # the lead-in lines of the two-segment clips (user voice only)
echo "== $(date) node $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "== events $EVENTS -> $OUT ($EXTRA)"
t0=$(date +%s)
python -I $W/synth/scripts/tts_events.py --events "$EVENTS" --index $INDEX --out "$OUT" --seed ${SEED:-0} $EXTRA
echo "== wall $(( $(date +%s) - t0 )) s"
echo TTS_JOB_DONE
