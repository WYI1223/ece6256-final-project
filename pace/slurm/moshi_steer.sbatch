#!/bin/bash
# B4 of design/task_pool.md: at inference, add alpha x (class gap) along a direction to the residual stream after transformer
# layer LAYER during the event window, for several alphas, and read the behaviour with the VAD proxies. For each alpha,
# run_moshi_offline.py --steer_dir over LIMIT clips of each arm; the alpha = 0 pass is the control and is linked into the
# other passes as clean_output.wav / clean_output_text.json, so vad_metrics.py's "clean" columns and divergence_s compare
# each alpha with the unsteered run of the same clip (same seed). Then summarize_runs.py --compact across the alphas.
# One H100, about 50 min for 4 alphas x 2 arms x 30 clips (CUDA graphs on; with NO_CUDA_GRAPH=1 about 3 h).
#   cd $W/logs && sbatch $W/pace/slurm/moshi_steer.sbatch
#   cd $W/logs && DIR=$W/pace/results/steer/moshi_L16_respond_near_plain.npy ALPHAS="0 -1 -2" sbatch $W/pace/slurm/moshi_steer.sbatch
# Env (all optional): W (scratch root, default ~/scratch/ece6256), DATA ($W/data/synth/fdb_test_v0), ARMS ("st_near_plain int_near"),
#   LIMIT (30), DIR (.npy from pace/scripts/steer_directions.py, default the probe direction of the near-field plain cell;
#   its .json sidecar must sit next to it), ALPHAS ("0 -1 -2 -4"; negative = away from the positive side named in the .json),
#   SCALE (auto = the class gap from the .json, or a number in raw units), LAYER (16), WINDOW ("0,4" seconds around the onset),
#   OUT (moshi_steer_v0), HF_HOME ($W/hf), LORA (optional).
# Another account: see moshi_force_text.sbatch (copy the test set and the weights, set W / DATA / HF_HOME).
#SBATCH -J wyi-fd-moshi_steer
#SBATCH -o moshi_steer_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 01:30:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
DATA=${DATA:-$W/data/synth/fdb_test_v0}
ARMS=${ARMS:-"st_near_plain int_near"}
LIMIT=${LIMIT:-30}
DIR=${DIR:-$W/pace/results/steer/moshi_L16_probe_near_plain.npy}
ALPHAS=${ALPHAS:-"0 -1 -2 -4"}
SCALE=${SCALE:-auto}
LAYER=${LAYER:-16}
WINDOW=${WINDOW:-"0,4"}
OUT=${OUT:-moshi_steer_v0}
LORA=${LORA:-}
export HF_HOME=${HF_HOME:-$W/hf} HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1
LORA_ARGS=""
if [ -n "$LORA" ]; then
  [ -f "$LORA/lora.safetensors" ] && [ -f "$LORA/config.json" ] || { echo "LORA=$LORA has no lora.safetensors + config.json" >&2; exit 1; }
  LORA_ARGS="--lora_weight $LORA/lora.safetensors --config_path $LORA/config.json"
fi
[ -f "$DIR" ] || { echo "DIR=$DIR not found (run pace/scripts/steer_directions.py and copy pace/results/steer/ here)" >&2; exit 1; }
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
RUN="$W/runs/$OUT"
mkdir -p "$RUN"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  OUT=$OUT ARMS=$ARMS LIMIT=$LIMIT DIR=$DIR ALPHAS=$ALPHAS SCALE=$SCALE LAYER=$LAYER WINDOW=$WINDOW"
cd "$W/pilot_R/scripts"
T0=$(date +%s)
for a in $ALPHAS; do
  echo "== alpha $a =="
  S=$(date +%s)
  python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/alpha_$a/raw" --tasks $ARMS --prefix "" --limit "$LIMIT" \
    --steer_dir "$DIR" --steer_alpha "$a" --steer_scale "$SCALE" --steer_layer "$LAYER" --steer_window "$WINDOW" $LORA_ARGS
  echo "== alpha $a wall: $(( $(date +%s) - S )) s"
done
echo "== linking the alpha_0 outputs as the clean control of every other alpha =="
for a in $ALPHAS; do
  [ "$a" = "0" ] && continue
  for arm in $ARMS; do
    for d in "$RUN/alpha_$a/raw/$arm"/*/; do
      n=$(basename "$d")
      [ -f "$RUN/alpha_0/raw/$arm/$n/output.wav" ] || continue
      ln -sfn "../../../../alpha_0/raw/$arm/$n/output.wav" "$d/clean_output.wav"
      ln -sfn "../../../../alpha_0/raw/$arm/$n/output_text.json" "$d/clean_output_text.json"
    done
  done
done
echo "== VAD metrics per alpha (clean = alpha 0) =="
NAMED=""
for a in $ALPHAS; do
  python -I "$W/pace/scripts/vad_metrics.py" --run_root "$RUN/alpha_$a/raw" --tasks $ARMS --out "$RUN/vad_alpha_$a.csv" --quiet
  NAMED="$NAMED alpha$a=$RUN/vad_alpha_$a.csv"
done
python -I "$W/pace/scripts/summarize_runs.py" --compact $NAMED | tee "$RUN/steer_summary.md"
cp "$RUN/steer_summary.md" "$W/logs/steer_summary_${SLURM_JOB_ID:-local}.md" 2>/dev/null || true
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
du -sh "$RUN"
echo STEER_DONE
