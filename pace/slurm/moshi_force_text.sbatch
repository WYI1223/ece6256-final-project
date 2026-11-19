#!/bin/bash
# B3 of design/task_pool.md: force a sentence into Moshi's text stream shortly after the event and see whether the audio
# follows. Runs run_moshi_offline.py --force_text over LIMIT clips of each arm (near-field plain cells by default), then the
# same clips without forcing (the baseline, same seed, so the trajectories agree until the forced step), then
# scripts/force_text_check.py (Whisper on the output around the forced span). One H100, about 15 min for 2 x 20 clips.
#   cd $W/logs && sbatch $W/pace/slurm/moshi_force_text.sbatch
#   cd $W/logs && FORCE_TEXT="Hold on, was that for me?" FORCE_AT=0.8 LIMIT=10 sbatch $W/pace/slurm/moshi_force_text.sbatch
# Env (all optional): W (scratch root, default ~/scratch/ece6256; needs pilot_R/, pace/, envs/moshi-ft, the HF cache under
#   HF_HOME with kyutai/moshiko-pytorch-bf16, and the test set under DATA), DATA (default $W/data/synth/fdb_test_v0),
#   ARMS ("st_near_plain int_near"), LIMIT (20), FORCE_TEXT ("Sorry, were you talking to me?"), FORCE_AT (0.4 s after the
#   event onset), FPW (frames per word, 4), OUT (run name, moshi_force_v0), HF_HOME ($W/hf), LORA (<ckpt>/consolidated, optional),
#   BASELINE=skip to skip the unforced pass.
# Another account: copy data/synth/fdb_test_v0 (1.4 GB) and the moshiko weights into your own scratch, or ask the owner for
# read access, and set W / DATA / HF_HOME accordingly; pilot_R/scripts and pace/scripts come from the repo.
#SBATCH -J wyi-fd-moshi_force
#SBATCH -o moshi_force_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 00:40:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
DATA=${DATA:-$W/data/synth/fdb_test_v0}
ARMS=${ARMS:-"st_near_plain int_near"}
LIMIT=${LIMIT:-20}
FORCE_TEXT=${FORCE_TEXT:-"Sorry, were you talking to me?"}
FORCE_AT=${FORCE_AT:-0.4}
FPW=${FPW:-4}
OUT=${OUT:-moshi_force_v0}
LORA=${LORA:-}
BASELINE=${BASELINE:-run}
export HF_HOME=${HF_HOME:-$W/hf} HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1
LORA_ARGS=""
if [ -n "$LORA" ]; then
  [ -f "$LORA/lora.safetensors" ] && [ -f "$LORA/config.json" ] || { echo "LORA=$LORA has no lora.safetensors + config.json" >&2; exit 1; }
  LORA_ARGS="--lora_weight $LORA/lora.safetensors --config_path $LORA/config.json"
fi
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
RUN="$W/runs/$OUT"
mkdir -p "$RUN"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  OUT=$OUT ARMS=$ARMS LIMIT=$LIMIT FORCE_AT=$FORCE_AT FPW=$FPW LORA=${LORA:-none}"
echo "== text: $FORCE_TEXT"
cd "$W/pilot_R/scripts"
T0=$(date +%s)
echo "== 1. forced pass =="
python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $ARMS --prefix "" --limit "$LIMIT" \
  --force_text "$FORCE_TEXT" --force_at "$FORCE_AT" --force_frames_per_word "$FPW" $LORA_ARGS
echo "== forced pass wall: $(( $(date +%s) - T0 )) s"
BASE_ARG=""
if [ "$BASELINE" != "skip" ]; then
  echo "== 2. unforced pass over the same clips (baseline) =="
  S=$(date +%s)
  python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/baseline" --tasks $ARMS --prefix "" --limit "$LIMIT" $LORA_ARGS
  echo "== baseline wall: $(( $(date +%s) - S )) s"
  BASE_ARG="--baseline_root $RUN/baseline"
fi
echo "== 3. did the audio follow? (Whisper) =="
python -I "$W/pace/scripts/force_text_check.py" --run_root "$RUN/raw" --tasks $ARMS $BASE_ARG --out "$RUN/force_check" --show 20
cp "$RUN/force_check.md" "$RUN/force_check.csv" "$W/logs/" 2>/dev/null || true
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
du -sh "$RUN"
echo FORCE_DONE
