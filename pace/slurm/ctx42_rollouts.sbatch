#!/bin/bash
# Design 42.1: rollouts / dev-probe runs of a model on the tree clips of the 85-pair protocol (pace/scripts/ctx_branch_rollouts.py), one H100.
# The clips come as one tar ($CLIPS_TAR, made off ICE by synth/scripts/render_tree_protocol.py) and are unpacked on node-local disk; the
# outputs are packed into one tar on scratch at the end (file-count quota), then the node-local copy goes.
# Env: LORA (consolidated dir: lora.safetensors + config.json; empty = base), NAME (run name), SET (train | probe | probe3/probe), K (4;
# 0 = plain run), SEED (4242), SHARD (i/m, default 0/1), CLIPS_TAR ($W/data/synth/ctx42_clips.tar), LIMIT (0 = all).
#   cd $W/logs && NAME=ctx3f_s0_train SET=train K=4 SHARD=0/4 LORA=$W/runs/lora_dlg_ctx3f_nall_s0_7367165/checkpoints/checkpoint_001500/consolidated \
#     sbatch -p coe-gpu -w <good node> -t 02:30:00 $W/pace/slurm/ctx42_rollouts.sbatch
#SBATCH -J wyi-fd-ctx42-roll
#SBATCH -o ctx42_roll_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 02:30:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
NAME=${NAME:?NAME=run name}
SET=${SET:-train}; K=${K:-4}; SEED=${SEED:-4242}; SHARD=${SHARD:-0/1}; LIMIT=${LIMIT:-0}
CLIPS_TAR=${CLIPS_TAR:-$W/data/synth/ctx42_clips.tar}
LORA=${LORA:-}
LORA_ARGS=""
if [ -n "$LORA" ]; then
  [ -f "$LORA/lora.safetensors" ] && [ -f "$LORA/config.json" ] || { echo "LORA=$LORA has no lora.safetensors + config.json" >&2; exit 1; }
  LORA_ARGS="--lora_weight $LORA/lora.safetensors --config_path $LORA/config.json"
fi
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: $SLURM_JOB_ID  $(date)  NAME=$NAME SET=$SET K=$K SEED=$SEED SHARD=$SHARD LORA=${LORA:-base}"
echo "== quota used: $(quota)"
for i in 1 2 3 4 5 6; do
  python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up (resubmit elsewhere)"; exit 3; }
done
L="${TMPDIR:-/tmp}/wyi_ctx42_${SLURM_JOB_ID}"
mkdir -p "$L"
trap 'rm -rf "$L"' EXIT
echo "== unpacking $CLIPS_TAR ($SET) to $L"
tar -xf "$CLIPS_TAR" -C "$L" "ctx42_clips/$SET"
N_CLIPS=$(find "$L/ctx42_clips/$SET" -name script.json | wc -l)
echo "== $N_CLIPS clips"
LIM=""; [ "$LIMIT" != "0" ] && LIM="--limit $LIMIT"
DAG=""; [ "${DAGGER:-0}" = "1" ] && DAG="--dagger --beta ${BETA:-0.5}"   # design 42b collection (K=0)
S=$(date +%s)
python -I "$W/pace/scripts/ctx_branch_rollouts.py" --data_root "$L/ctx42_clips/$SET" --out "$L/out" --k "$K" --seed "$SEED" --shard "$SHARD" $LORA_ARGS $LIM $DAG
echo "== rollout wall: $(( $(date +%s) - S )) s"
python - "$L/out/rollouts.jsonl" <<'PY'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
c = collections.Counter((r["tree_pair"], r["arm"]) for r in rows)
sp = collections.defaultdict(list)
for r in rows:
    sp[(r["tree_pair"], r["arm"])].append(r["spoke_after_event"])
for k in sorted(c):
    print(f"== {k}: {c[k]} runs, spoke {100 * sum(sp[k]) / len(sp[k]):.0f}%")
g = collections.defaultdict(list)
for r in rows:
    if r.get("k") is not None:
        g[(r["arm"], r["n"])].append(r["spoke_after_event"])
if g:
    mixed = sum(1 for v in g.values() if 0 < sum(v) < len(v))
    print(f"== groups with both outcomes: {mixed} / {len(g)} ({100 * mixed / len(g):.0f}%)")
PY
OUT_DIR="$W/runs/ctx42"
mkdir -p "$OUT_DIR"
TARF="$OUT_DIR/${NAME}_$(echo "$SHARD" | tr '/' 'of')_${SLURM_JOB_ID}.tar"
tar -cf "$TARF" -C "$L" out
n_in=$(find "$L/out" -type f | wc -l); n_tar=$(tar -tf "$TARF" | grep -vc '/$')
[ "$n_in" = "$n_tar" ] || { echo "== tar check failed: $n_in files, $n_tar in the tar" >&2; exit 4; }
echo "== packed $n_tar files -> $TARF ($(du -h "$TARF" | cut -f1)), md5 $(md5sum "$TARF" | cut -d' ' -f1)"
echo "== quota used: $(quota)"
echo CTX42_ROLL_DONE
