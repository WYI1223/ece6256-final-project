#!/bin/bash
# LoRA fine-tuning of Moshiko-7B on a synthetic side-talk set (synth/ pipeline output), one H100, PACE-ICE.
# Submit from $W/logs, e.g.
#   sbatch --export=ALL,TRAIN=$W/data/synth/train_both_v0/train.jsonl,NAME=lora_both_v0 $W/pace/slurm/lora_sidetalk.sbatch
# Optional env: EVAL (jsonl), STEPS (2000), BATCH (8), DUR (40: the synth clips are 9-39 s, every clip is one
# window; 60 only adds padding), LR (2e-6), SEED (0), CKPT_FREQ (500; 1000 keeps only the 1,000- and 2,000-step
# adapters, 1.5 GB per run instead of 2.2).
# Output: $W/runs/<NAME>_s<SEED>_<jobid>/ with checkpoints/ (adapters), metrics.train.jsonl, args.yaml; the filled
# config and the filtered clip list in $W/configs/<NAME>_s<SEED>_<jobid>.{yaml,train.jsonl}.
#SBATCH -J wyi-fd-lora_sidetalk
#SBATCH -o lora_sidetalk_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 08:00:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" TOKENIZERS_PARALLELISM=false
source /etc/profile.d/z00_lmod_pace.sh
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"

TRAIN=${TRAIN:?TRAIN=path to train.jsonl}
NAME=${NAME:-lora_sidetalk}
EVAL=${EVAL:-}
STEPS=${STEPS:-2000}; BATCH=${BATCH:-8}; DUR=${DUR:-40}; LR=${LR:-2e-6}; SEED=${SEED:-0}; CKPT_FREQ=${CKPT_FREQ:-500}
DO_EVAL=false; [ -n "$EVAL" ] && DO_EVAL=true

echo "== node: $(hostname)  job: $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== train: $TRAIN ($(wc -l < "$TRAIN") clips, $(python -c "import json,sys;print(round(sum(json.loads(l)['duration'] for l in open(sys.argv[1]))/3600,2))" "$TRAIN") h)"
RUN="$W/runs/${NAME}_s${SEED}_${SLURM_JOB_ID}"
CFG="$W/configs/${NAME}_s${SEED}_${SLURM_JOB_ID}.yaml"
# train.py creates the run dir itself and refuses one that already exists, so nothing is written there beforehand
# (the first three runs on 2026-11-09 failed on exactly that after a mkdir here).
# moshi-finetune's loader opens <clip>.json for every clip and crashes if it is missing, so keep only clips
# whose whisper alignment exists (annotate.py writes <clip>.json.err for failures); the filtered list sits next to the config.
TRAIN_USED="$W/configs/${NAME}_s${SEED}_${SLURM_JOB_ID}.train.jsonl"
python - "$TRAIN" "$TRAIN_USED" <<'PY'
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src) if l.strip()]
keep = [r for r in rows if os.path.exists(os.path.splitext(r["path"])[0] + ".json")]
with open(dst, "w") as f:
    for r in keep:
        f.write(json.dumps(r) + "\n")
print(f"== {len(keep)} of {len(rows)} clips have an alignment json; {sum(r['duration'] for r in keep)/3600:.2f} h used")
PY
TRAIN="$TRAIN_USED"
sed "s#__TRAIN__#$TRAIN#g; s#__EVAL__#$EVAL#g; s#__RUN__#$RUN#g; s#__STEPS__#$STEPS#g; s#__BATCH__#$BATCH#g; s#__DUR__#$DUR#g; s#__LR__#$LR#g; s#__SEED__#$SEED#g; s#__CKPT_FREQ__#$CKPT_FREQ#g; s#__DO_EVAL__#$DO_EVAL#g" \
    "$W/pace/configs/lora_sidetalk.template.yaml" > "$CFG"
echo "== config: $CFG"; cat "$CFG"

cd "$W/moshi-finetune"
echo "== moshi-finetune @ $(git rev-parse --short HEAD)"
START=$(date +%s)
torchrun --nproc-per-node 1 --master_port $((20000 + RANDOM % 20000)) -m train "$CFG"
echo "== train wall time: $(( $(date +%s) - START )) s"
tail -2 "$RUN/metrics.train.jsonl" | cut -c1-300
du -sh "$RUN"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo LORA_DONE
