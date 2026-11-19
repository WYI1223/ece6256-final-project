#!/bin/bash
# Positive control of the memory check (design/clarify_once.md section 4.5), condition P1: the M1 timeline with E1 muted and
# the same name and relation said to Moshi directly ("Oh, by the way, I was just talking to <name>, my <relation>. Anyway,"),
# then the memory question W2 / W3 in the Q2 slot. One job, one H100, four steps:
#   1. synth/scripts/tts_events.py --lead renders the lead_pb line of every event (chatterbox venv; the other lead lines
#      are already in the manifest and are skipped)
#   2. synth/scripts/render_set.py --format fdb2 --cond P1 into the W2 and W3 sets (next to M0 / M1)
#   3. Moshi over both sets (pilot_R/scripts/run_moshi_offline.py, the same seed and sampling as every other run)
#   4. scripts/memory_check.py and scripts/clarify_pilot_check.py --arms mem --csv per set; wavs deleted
# Chained into one job because of the per-user limits on submitted jobs (50) and running GPU-minutes (1920).
#   cd $W/logs && sbatch $W/pace/slurm/clarify_poscontrol.sbatch
# Env: W (default ~/scratch/ece6256), LIMIT (clips per set, pilot; default 0 = all 126).
#SBATCH -J wyi-fd-clar_pos
#SBATCH -o clar_pos_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 01:30:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
LIMIT=${LIMIT:-0}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  LIMIT=$LIMIT"
echo "== inodes used: $(lfs quota -u $USER /storage/ice1 | tail -1 | awk '{print $6}')"
T0=$(date +%s)

echo "== 1. lead_pb lines in the user's voice (chatterbox) =="
source "$W/envs/chatterbox/bin/activate"
python -I "$W/synth/scripts/tts_events.py" --events "$W/synth/events/test_v0.jsonl" \
  --index "$W/data/behavior_sd/index/test.jsonl" "$W/data/behavior_sd/index/validation.jsonl" \
  --out "$W/data/synth/tts_test_v0" --seed 0 --lead
echo "== tts wall: $(( $(date +%s) - T0 )) s; lead_pb lines in the manifest: $(grep -c '"lead_pb"' "$W/data/synth/tts_test_v0/manifest.jsonl")"

source "$W/envs/moshi-ft/bin/activate"
echo "== 2. render P1 into the W2 and W3 sets =="
R="python -I $W/synth/scripts/render_set.py --format fdb2 --events $W/synth/events/test_v0.jsonl --index $W/data/behavior_sd/index/test.jsonl --tts $W/data/synth/tts_test_v0/manifest.jsonl --libri $W/data/librispeech/LibriSpeech/dev-clean"
$R --cond P1 --memq_key lead_memq2 --out "$W/data/synth/fdb2_test_v0_mq2" | tail -3
$R --cond P1 --memq_key lead_memq3 --out "$W/data/synth/fdb2_test_v0_mq3" | tail -3

cd "$W/pilot_R/scripts"
for w in 2 3; do
  RUN="$W/runs/moshi_clarify_P1_w$w"
  mkdir -p "$RUN"
  echo "== 3. Moshi over P1 W$w -> $RUN =="
  S=$(date +%s)
  python -I run_moshi_offline.py --data_root "$W/data/synth/fdb2_test_v0_mq$w/P1" --out_root "$RUN/raw" --tasks mem --prefix "" --limit "$LIMIT"
  echo "== inference wall time W$w: $(( $(date +%s) - S )) s"
  echo "== 4. scoring W$w =="
  python -I "$W/pace/scripts/memory_check.py" --run_root "$RUN/raw" --out "$RUN/memory.csv" --show 8
  python -I "$W/pace/scripts/clarify_pilot_check.py" --run_root "$RUN/raw" --arms mem --show 0 --csv "$RUN/clip_checks.csv" | tail -2
  n=$(find "$RUN/raw" -name '*.wav' -type f -print -delete | wc -l)
  echo "== deleted $n wav files under $RUN/raw"
  du -sh "$RUN"
done
echo "== inodes used: $(lfs quota -u $USER /storage/ice1 | tail -1 | awk '{print $6}')"
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
echo POSCONTROL_DONE
