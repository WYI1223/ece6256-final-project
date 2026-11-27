#!/bin/bash
# HumDial-FDBench sealed English test (design/dialogue_test.md 40.3 / 40.11 / 40.12): Moshi (+ LoRA) through the FDB v1.5 path of
# pilot_R/scripts/run_moshi_offline.py (design 37.4-37.8: whole input.wav fed frame by frame, seed 4242, server.py convention),
# on the layout written by pace/scripts/humdial_extract_en.py. PASS=raw feeds <id>/input.wav of the four subsets; PASS=clean
# feeds <id>/clean_input.wav of the three subsets that have one (others_talk_to_user_before has no clean pass in the pack).
# Outputs: runs/humdial_en16_$SYS/raw/<subset>/<id>/{output.flac, output_text.json, clean_output.flac, clean_output_text.json}
# (--out_format flac16: 16-bit FLAC, as the official HumDial client stores 16-bit audio; the float32 wav would not fit the quota)
# (--no_copy_inputs: the inputs are not copied, file quota). Transcripts and labels: pace/slurm/humdial_asr.sbatch, then
# pace/scripts/humdial_judge.py.
#   smoke: cd $W/logs && SYS=base PASS=raw DATA=$W/data/fdb_v1_5/v1_5 TASKS=talking_to_other LIMIT=2 OUT=humdial_smoke_base sbatch -t 00:20:00 -p coe-gpu -w <node> $W/pace/slurm/humdial_infer.sbatch
#   run:   cd $W/logs && SYS=cap2_nall_s0 PASS=raw sbatch -p coe-gpu -w <node> $W/pace/slurm/humdial_infer.sbatch   (+ PASS=clean)
#SBATCH -J wyi-fd-humdial
#SBATCH -o humdial_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 03:00:00
set -uo pipefail
W=${W:-$HOME/scratch/ece6256}
SYS=${SYS:?SYS=base|dpo2_nall_s0|cap2_nall_s0|cap2_nall_s1}
PASS=${PASS:?PASS=raw|clean}
DATA=${DATA:-$W/data/humdial_fdbench/en_test}
OUT=${OUT:-humdial_en16_$SYS}
LIMIT=${LIMIT:-0}
if [ "$PASS" = raw ]; then TASKS=${TASKS:-"talk_to_others others_talk_to_user_after others_talk_to_user_before ask"}; PREFIX=""
else TASKS=${TASKS:-"talk_to_others others_talk_to_user_after ask"}; PREFIX=clean_; fi
case "$SYS" in
  base) LORA="" ;;
  dpo2_nall_s0) LORA=$W/runs/lora_dlg_dpo2_nall_s0_7271756/checkpoints/checkpoint_001000/consolidated ;;
  cap2_nall_s0) LORA=$W/runs/lora_dlg_cap2_nall_s0_7298995/checkpoints/checkpoint_001000/consolidated ;;
  cap2_nall_s1) LORA=$W/runs/lora_dlg_cap2_nall_s1_7331540/checkpoints/checkpoint_001000/consolidated ;;
  *) echo "unknown SYS=$SYS" >&2; exit 2 ;;
esac
LORA_ARGS=""
[ -n "$LORA" ] && LORA_ARGS="--lora_weight $LORA/lora.safetensors --config_path $LORA/config.json"
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  SYS=$SYS PASS=$PASS TASKS=$TASKS LIMIT=$LIMIT LORA=${LORA:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU"; exit 3; }
python -B -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "CUDA not available on $(hostname)"; exit 3; }
[ -n "$LORA" ] && md5sum "$LORA/lora.safetensors" "$LORA/config.json"
RUN="$W/runs/$OUT"
mkdir -p "$RUN/raw"
cd "$W/pilot_R/scripts"
T0=$(date +%s)
python -I -B run_moshi_offline.py --data_root "$DATA" --out_root "$RUN/raw" --tasks $TASKS --prefix "$PREFIX" --limit "$LIMIT" --no_copy_inputs --out_format flac16 $LORA_ARGS
RC=$?
echo "== inference exit $RC, wall $(( $(date +%s) - T0 )) s"
for t in $TASKS; do echo "$t: $(ls "$RUN"/raw/$t/*/${PREFIX}output.flac 2>/dev/null | wc -l) ${PREFIX}output.flac"; done
du -sh "$RUN"
[ $RC -eq 0 ] && echo HUMDIAL_INFER_DONE
exit $RC
