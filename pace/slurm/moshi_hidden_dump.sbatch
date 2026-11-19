#!/bin/bash
# Moshi (base or + LoRA adapter) over the overlapped pass of a synth FDB-format set, dumping the temporal transformer's
# hidden states around the event onset for the addressee probe (pace/scripts/probe_addressee.py). One H100.
#   cd $W/logs && OUT=hid_moshi_v0 sbatch $W/pace/slurm/moshi_hidden_dump.sbatch
#   cd $W/logs && OUT=hid_lora_both_v0 LORA=$W/runs/lora_both_v0_s0_6912039/checkpoints/checkpoint_002000/consolidated sbatch ...
# Env: DATA (default fdb_test_v0), TASKS (default: the eight same-distance arms), OUT (run dir name under runs/),
#      LORA (<ckpt>/consolidated), LIMIT (clips per arm, smoke), LAYERS (16,24,out), WINDOW (-1,4 s around t0),
#      KEEP_WAV (0: delete every wav under raw/ afterwards, the default here; the json stays).
# Output: runs/$OUT/hidden/<arm>/<n>.npz (fp16 [steps, 4096] per layer + step times, text ids, t0/t1), runs/$OUT/raw/.
#SBATCH -J wyi-fd-moshi_hid
#SBATCH -o moshi_hid_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 04:30:00
set -euo pipefail
# the hooks need the Python forward to run every step: no CUDA graph, no torch.compile (slower than the eval runs)
export NO_CUDA_GRAPH=1 NO_TORCH_COMPILE=1
W=${W:-$HOME/scratch/ece6256}
DATA=${DATA:-$W/data/synth/fdb_test_v0}
TASKS=${TASKS:-"st_far_voc st_far_plain st_far_neutral int_far st_near_voc st_near_plain int_near int_near_voc"}
OUT=${OUT:-hid_moshi_v0}
LORA=${LORA:-}
LIMIT=${LIMIT:-0}
LAYERS=${LAYERS:-16,24,out}
WINDOW=${WINDOW:--1,4}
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

echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  DATA=$DATA OUT=$OUT LORA=${LORA:-none} LIMIT=$LIMIT LAYERS=$LAYERS WINDOW=$WINDOW"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
RUN="$W/runs/$OUT"
mkdir -p "$RUN"
cd "$W/pilot_R/scripts"
START=$(date +%s)
python -I run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $TASKS --prefix "" --limit "$LIMIT" \
    --dump_hidden "$RUN/hidden" --dump_layers "$LAYERS" --dump_window="$WINDOW" $LORA_ARGS
echo "== inference wall time: $(( $(date +%s) - START )) s"
echo "== FDB-format transcripts from Moshi's text stream =="
python -I "$W/pace/scripts/moshi_text_to_fdb_json.py" "$RUN/raw" --tasks $TASKS || echo "(transcript step skipped: $?)"
if [ "${KEEP_WAV:-0}" = "0" ]; then
  n=$(find "$RUN/raw" -name '*.wav' -type f -print -delete | wc -l)
  echo "== KEEP_WAV=0: deleted $n wav files under $RUN/raw"
fi
echo "== $(find "$RUN/hidden" -name '*.npz' | wc -l) npz files, $(du -sh "$RUN/hidden" | cut -f1)"
echo "== done: $(date)"
echo HID_DONE
