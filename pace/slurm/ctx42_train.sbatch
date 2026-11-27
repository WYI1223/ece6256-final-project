#!/bin/bash
# Design 42.1, one chained job on one H100: (1) the on-policy pairs from the rollout tars, built on node-local disk (pace/scripts/
# ctx_branch_pairs.py decodes the sampled codes; nothing of the pairs is written to scratch but the summary); (2) the DPO reference pass
# and (3) the 1,000-step DPO training through pace/slurm/lora_dialogue.sbatch (run as a script inside this job: dpo2's three pair sources
# + the context pairs, 1:1:1:1, three tags, tag weight 2, FW_OUT 0.1); (4) optionally the dev probe (probe 2, plain runs) of the trained
# adapter (PROBE=1), packed into one tar.
# Env: NAME (lora_dlg_ctx4p_nall_s0), INIT_LORA (the start's lora.safetensors; also the reference model), ROLL_TARS (space-separated rollout
# tars of ctx42_rollouts.sbatch), MAIN (the dpo2 run whose three filtered lists are reused: $W/configs/<MAIN>.train{,1,2}.jsonl),
# CAP (400), STEPS (1000), PROBE (1), CLIPS_TAR ($W/data/synth/ctx42_clips.tar), PAIR_SEED (42).
#   cd $W/logs && NAME=lora_dlg_ctx4p_nall_s0 INIT_LORA=$W/runs/lora_dlg_ctx3f_nall_s0_7367165/checkpoints/checkpoint_001500/consolidated/lora.safetensors \
#     ROLL_TARS="$(ls $W/runs/ctx42/ctx3f_s0_train_*.tar | tr '\n' ' ')" sbatch --exclude=atl1-1-03-011-28-0 -t 04:30:00 $W/pace/slurm/ctx42_train.sbatch
#SBATCH -J wyi-fd-ctx42-train
#SBATCH -o ctx42_train_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 04:30:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
NAME=${NAME:?NAME}; INIT_LORA=${INIT_LORA:?INIT_LORA}; ROLL_TARS=${ROLL_TARS:?ROLL_TARS}
MAIN=${MAIN:-lora_dlg_dpo2_nall_s0_7271756}; CAP=${CAP:-400}; STEPS=${STEPS:-1000}; PROBE=${PROBE:-1}; PAIR_SEED=${PAIR_SEED:-42}
CLIPS_TAR=${CLIPS_TAR:-$W/data/synth/ctx42_clips.tar}
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: $SLURM_JOB_ID  $(date)  NAME=$NAME INIT_LORA=$INIT_LORA MAIN=$MAIN CAP=$CAP STEPS=$STEPS"
echo "== quota used: $(quota)"
[ -f "$INIT_LORA" ] || { echo "no $INIT_LORA" >&2; exit 1; }
for f in "$W/configs/$MAIN.train.jsonl" "$W/configs/$MAIN.train1.jsonl" "$W/configs/$MAIN.train2.jsonl"; do [ -f "$f" ] || { echo "no $f" >&2; exit 1; }; done
L="${TMPDIR:-/tmp}/wyi_ctx42t_${SLURM_JOB_ID}"
mkdir -p "$L/roll"
trap 'rm -rf "$L"' EXIT
tar -xf "$CLIPS_TAR" -C "$L" ctx42_clips/train ctx42_clips/probe
ROOTS=""
i=0
for t in $ROLL_TARS; do
  mkdir -p "$L/roll/$i"; tar -xf "$t" -C "$L/roll/$i"; ROOTS="$ROOTS $L/roll/$i/out"; i=$((i + 1))
done
echo "== 1. pairs from $i rollout tars"
S=$(date +%s)
python -I "$W/pace/scripts/ctx_branch_pairs.py" --rollouts $ROOTS --clips "$L/ctx42_clips/train" --dst "$L/pairs" --cap "$CAP" --seed "$PAIR_SEED" ${PAIR_EXTRA:-}
echo "== pairs wall: $(( $(date +%s) - S )) s"
mkdir -p "$W/runs/ctx42"
cp "$L/pairs/pairs_summary.json" "$W/runs/ctx42/${NAME}_pairs_summary_${SLURM_JOB_ID}.json"
CTX="$L/pairs/train_ctx42.jsonl"
[ -s "$CTX" ] || { echo "no pairs written" >&2; exit 5; }
TRAIN_SPEC="$W/configs/$MAIN.train.jsonl:1,$W/configs/$MAIN.train1.jsonl:1,$W/configs/$MAIN.train2.jsonl:1,$CTX:1"
COMMON="INIT_LORA=$INIT_LORA DPO=1 TAG=1 TAG_IDS=1019,850,1443 TAG_W=2 FW_OUT=0.1"
echo "== 2. DPO reference pass (the start's log-probabilities on every pair)"
env $COMMON NAME="${NAME}_ref" STEPS=1 TRAIN="$TRAIN_SPEC" bash "$W/pace/slurm/lora_dialogue.sbatch"
REF0="$W/runs/${NAME}_ref_s0_${SLURM_JOB_ID}/dpo_ref.json"
[ -s "$REF0" ] || { echo "no reference json $REF0" >&2; exit 6; }
# the reference pass drops the last incomplete batch: the pairs it skipped get a second pass (each repeated up to a multiple of the batch)
FILL="$L/ref_fill.jsonl"
python - "$REF0" "$FILL" $(ls "$W/configs/${NAME}_ref_s0_${SLURM_JOB_ID}".train*.jsonl) <<'PY'
import json, sys
ref = json.load(open(sys.argv[1]))
rows = []
for p in sys.argv[3:]:
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            for n in r.get("neg") or []:
                if r["path"] + "|" + n not in ref:
                    rows.append(dict(r, neg=[n]))
k = len(rows)
while rows and len(rows) % 4:
    rows.append(rows[len(rows) % k])
open(sys.argv[2], "w").write("".join(json.dumps(r) + "\n" for r in rows))
print(f"== reference pass: {len(ref)} pairs; {k} skipped pairs go into a second pass ({len(rows)} rows)")
PY
REF="$W/runs/${NAME}_ref_s0_${SLURM_JOB_ID}/dpo_ref_merged.json"
if [ -s "$FILL" ]; then
  env $COMMON NAME="${NAME}_ref2" STEPS=1 TRAIN="$FILL:1" bash "$W/pace/slurm/lora_dialogue.sbatch"
  python - "$REF0" "$W/runs/${NAME}_ref2_s0_${SLURM_JOB_ID}/dpo_ref.json" "$REF" <<'PY'
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
a.update(b)
json.dump(a, open(sys.argv[3], "w"))
print(f"== merged reference: {len(a)} pairs")
PY
else
  cp "$REF0" "$REF"
fi
echo "== 3. DPO training, $STEPS steps"
env $COMMON NAME="$NAME" STEPS="$STEPS" CKPT_FREQ="$STEPS" DPO_REF="$REF" TRAIN="$TRAIN_SPEC" bash "$W/pace/slurm/lora_dialogue.sbatch"
RUN="$W/runs/${NAME}_s0_${SLURM_JOB_ID}"
if [ "${NO_CKPT:-0}" = "1" ]; then echo "== NO_CKPT=1 (smoke): no adapter, no probe"; echo CTX42_TRAIN_DONE; exit 0; fi
CK=$(printf "%s/checkpoints/checkpoint_%06d/consolidated" "$RUN" "$STEPS")
[ -f "$CK/lora.safetensors" ] || { echo "no adapter at $CK" >&2; exit 7; }
echo "== adapter: $CK ($(du -sh "$CK" | cut -f1))"
if [ "$PROBE" = "1" ]; then
  echo "== 4. dev probe (probe 2, plain runs)"
  python -I "$W/pace/scripts/ctx_branch_rollouts.py" --data_root "$L/ctx42_clips/probe" --out "$L/probe_out" --k 0 --lora_weight "$CK/lora.safetensors" --config_path "$CK/config.json"
  TARF="$W/runs/ctx42/${NAME}_probe_${SLURM_JOB_ID}.tar"
  tar -cf "$TARF" -C "$L" probe_out
  echo "== packed $(tar -tf "$TARF" | grep -vc '/$') files -> $TARF ($(du -h "$TARF" | cut -f1))"
fi
echo "== quota used: $(quota)"
echo CTX42_TRAIN_DONE
