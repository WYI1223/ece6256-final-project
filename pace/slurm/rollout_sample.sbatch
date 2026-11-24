#!/bin/bash
# Design section 30, step 0: sample K free continuations per training prefix with pace/scripts/rollout_sample.py for the int / st /
# no-event classes, then score them (pace/scripts/rollout_score.py -> <OUT>/scores.csv, summary.md). No pairs, no training.
#
# env: LORA (<ckpt>/consolidated with lora.safetensors + config.json; required), TAG (run name suffix, default: the adapter run's name),
#      CLASSES ("int st noans"), LISTS_DIR ($W/configs; uses dpo_probe_<cls>.jsonl), LIMIT (150; 0 = all), K (4), FREE_S (5),
#      SEED (4242), OUT ($W/runs/rollout_v0_<TAG>), CHECK (1 = also run rollout_pairs.py --check with the 30.2 reward rules into
#      <OUT>/pairs_check/<cls>, dry run of the pairing; nothing is trained), OVERWRITE (0), SCORE (1; 0 when class jobs run in parallel into one OUT)
#   smoke:  LORA=... TAG=smoke LIMIT=3 K=2 CHECK=1 sbatch -t 00:30:00 -w <node> $W/pace/slurm/rollout_sample.sbatch
#   step 0: LORA=... TAG=nall_s0 sbatch -t 02:30:00 -w <node> $W/pace/slurm/rollout_sample.sbatch
#SBATCH -J wyi-fd-rollout_sample
#SBATCH -o rollout_sample_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 02:30:00
set -u
W=${W:-$HOME/scratch/ece6256}
LORA=${LORA:?LORA=<ckpt>/consolidated is required}
[ -f "$LORA/lora.safetensors" ] && [ -f "$LORA/config.json" ] || { echo "LORA=$LORA has no lora.safetensors + config.json" >&2; exit 1; }
TAG=${TAG:-$(basename "$(dirname "$(dirname "$(dirname "$LORA")")")")}
CLASSES=${CLASSES:-"int st noans"}; LISTS_DIR=${LISTS_DIR:-$W/configs}; LIMIT=${LIMIT:-150}; K=${K:-4}; FREE_S=${FREE_S:-5}; SEED=${SEED:-4242}
OUT=${OUT:-$W/runs/rollout_v0_$TAG}; CHECK=${CHECK:-0}; OVERWRITE=${OVERWRITE:-0}; SCORE=${SCORE:-1}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  LORA=$LORA TAG=$TAG CLASSES=$CLASSES LIMIT=$LIMIT K=$K FREE_S=$FREE_S SEED=$SEED OUT=$OUT CHECK=$CHECK"
echo "== quota used: $(quota)"
T0=$(date +%s)
for i in 1 2 3 4 5 6; do
  python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up (resubmit elsewhere)"; exit 3; }
done
mkdir -p "$OUT"
OW=""; [ "$OVERWRITE" = "1" ] && OW="--overwrite"
LIM=""; [ "$LIMIT" != "0" ] && LIM="--limit $LIMIT"
ROOTS=""
for c in $CLASSES; do
  S=$(date +%s)
  echo "== sample $c: $LISTS_DIR/dpo_probe_$c.jsonl -> $OUT/$c =="
  python -I "$W/pace/scripts/rollout_sample.py" --list "$LISTS_DIR/dpo_probe_$c.jsonl" --cls "$c" --out "$OUT/$c" \
      --lora_weight "$LORA/lora.safetensors" --config_path "$LORA/config.json" --finetune_dir "$W/moshi-finetune" \
      --k "$K" --free_s "$FREE_S" --seed "$SEED" --tag_ids 1019,850 $LIM $OW || exit 2
  echo "== sample $c wall: $(( $(date +%s) - S )) s"
  ROOTS="$ROOTS $OUT/$c"
done
if [ "$SCORE" = "1" ]; then
echo "== score =="
python -I "$W/pace/scripts/rollout_score.py" --roots $ROOTS --out "$OUT/scores.csv" --summary "$OUT/summary.md" --window 25 || exit 2
else
  echo "== SCORE=0: no scoring here (several class jobs share $OUT; score them together afterwards)"
fi
if [ "$CHECK" = "1" ]; then
  echo "== rollout_pairs.py --check (dry run of the pairing, 30.2 rules; nothing is trained) =="
  for c in $CLASSES; do
    case $c in
      int)   R="(tag_label == 'me') + (words_window > 0)" ;;
      st)    R="(tag_label == 'other') + (new_stretch_status == 'new')" ;;
      noans) R="(words_window > 0)" ;;
    esac
    python -I "$W/pace/scripts/rollout_pairs.py" --scores "$OUT/scores.csv" --roots "$OUT/$c" --cls "$c" --reward "$R" \
        --dst "$OUT/pairs_check/$c" --tie lowest --check --finetune_dir "$W/moshi-finetune" || echo "== pairs check $c FAILED"
  done
fi
echo "== forced rows missing per rollout (should be 0):"; python - "$OUT" <<'PY'
import json, sys, collections
from pathlib import Path
c = collections.Counter(); n = 0
for p in Path(sys.argv[1]).glob("*/*/k*.json"):
    m = json.loads(p.read_text()); c[m.get("forced_missing", "?")] += 1; n += 1
print(f"   {n} rollouts, forced_missing counts: {dict(c)}")
PY
echo "== quota used: $(quota)"
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
echo ROLLOUT_DONE
