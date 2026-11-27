#!/bin/bash
# Duplex-MPE sealed subset (design/dialogue_test.md 40.1 / 40.11 / 40.12): one system per job through the official runner
# (github step-out/Duplex-MPE de5b738, $W/third_party/dmpe/Duplex-MPE_de5b738, unmodified) with the Moshi adapter
# pace/scripts/dmpe_moshi_adapter.py (moshi-ft venv, kyutai/moshiko-pytorch-bf16 + optional LoRA), then the official rule-only
# score (no semantic labels: answer accuracy and the voiced half of silence preservation stay pending).
#   smoke: cd $W/logs && SYS=base DATA=$W/data/duplex_mpe/smoke1 OUT=dmpe_smoke1_base sbatch -t 00:30:00 -p coe-gpu -w <node> $W/pace/slurm/dmpe_run.sbatch
#   run:   cd $W/logs && SYS=cap2_nall_s0 sbatch -p coe-gpu -w <node> $W/pace/slurm/dmpe_run.sbatch
# SYS: base | dpo2_nall_s0 | cap2_nall_s0 | cap2_nall_s1 (adapters at the paths below, md5 checked in 40.12).
# Env: W, SYS, DATA ($W/data/duplex_mpe/sub200), OUT (dmpe_sub200_$SYS, under runs/), CONDITION (all), LIMIT (0).
#SBATCH -J wyi-fd-dmpe
#SBATCH -o dmpe_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 08:00:00
set -uo pipefail
W=${W:-$HOME/scratch/ece6256}
SYS=${SYS:?SYS=base|dpo2_nall_s0|cap2_nall_s0|cap2_nall_s1}
DATA=${DATA:-$W/data/duplex_mpe/sub200}
OUT=${OUT:-dmpe_sub200_$SYS}
CONDITION=${CONDITION:-all}
LIMIT=${LIMIT:-0}
case "$SYS" in
  base) LORA="" ;;
  dpo2_nall_s0) LORA=$W/runs/lora_dlg_dpo2_nall_s0_7271756/checkpoints/checkpoint_001000/consolidated ;;
  cap2_nall_s0) LORA=$W/runs/lora_dlg_cap2_nall_s0_7298995/checkpoints/checkpoint_001000/consolidated ;;
  cap2_nall_s1) LORA=$W/runs/lora_dlg_cap2_nall_s1_7331540/checkpoints/checkpoint_001000/consolidated ;;
  *) echo "unknown SYS=$SYS" >&2; exit 2 ;;
esac
export W HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  SYS=$SYS DATA=$DATA OUT=$OUT LORA=${LORA:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU"; exit 3; }
python -B -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "CUDA not available on $(hostname)"; exit 3; }
RUN="$W/runs/$OUT"
mkdir -p "$RUN"
[ -n "$LORA" ] && md5sum "$LORA/lora.safetensors" "$LORA/config.json"
python -B -c "
import json,sys
cfg={'hf_repo':'kyutai/moshiko-pytorch-bf16','lora_dir':sys.argv[1] or None,'text_log':sys.argv[2],'device':'cuda'}
json.dump(cfg,open(sys.argv[3],'w'),indent=1)" "$LORA" "$RUN/text_tokens.jsonl" "$RUN/model_config.json"
cat "$RUN/model_config.json"
T0=$(date +%s)
python -I -B "$W/pace/scripts/dmpe_run.py" run --data "$DATA" --model dmpe_moshi_adapter:factory --config "$RUN/model_config.json" \
  --out "$RUN" --condition "$CONDITION" --limit "$LIMIT"
RC=$?
echo "== run exit $RC, wall $(( $(date +%s) - T0 )) s"
python -I -B "$W/pace/scripts/dmpe_run.py" score --data "$DATA" --report "$RUN/report.json" --out "$RUN/scores_rule_only.json" || echo "SCORE FAILED"
du -sh "$RUN"; find "$RUN" -type f | wc -l
echo "== done $(date)"
[ $RC -eq 0 ] && echo DMPE_DONE
exit $RC
