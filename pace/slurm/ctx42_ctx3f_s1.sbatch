#!/bin/bash
# Design 42.1, the second start: the ctx3f recipe (41.16 / 41.17; run lora_dlg_ctx3f_nall_s0_7367165) from nall_s1, nothing else changed:
# the same four sources and weights (the rearranged interruptions 0.5 and side-talk 0.5 of $W/configs/lora_dlg_ctx3f_nall_s0_7367165.train{,1}.jsonl,
# the tree samples in the test layout with the three state tags, me 1 / other 1), tags 1019,850,1443 at weight 2, FW_OUT 0.1, 1,500
# steps, seed 0. The tree samples come as one tar ($TREES_TAR, data/synth/trees_v1f/...) unpacked on node-local disk; the list paths are
# rewritten to it and the state-tag copy is rebuilt there with synth/scripts/make_state_tags.py (the copy trees_v1f_s of 41.16 is not on ICE).
# The assistant's recordings inside the tree samples are nall_s0's (not re-recorded; design 42.6).
#   cd $W/logs && sbatch --exclude=atl1-1-03-011-28-0 -t 02:00:00 $W/pace/slurm/ctx42_ctx3f_s1.sbatch
#SBATCH -J wyi-fd-ctx42-ctx3f-s1
#SBATCH -o ctx42_ctx3f_s1_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 02:00:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
module load python/3.11.9 2>/dev/null || { source /etc/profile.d/z00_lmod_pace.sh; module load python/3.11.9; }
source "$W/envs/moshi-ft/bin/activate"
TREES_TAR=${TREES_TAR:-$W/data/synth/trees_v1f.tar}
SRC_CFG=${SRC_CFG:-$W/configs/lora_dlg_ctx3f_nall_s0_7367165}
INIT_LORA=${INIT_LORA:-$W/runs/lora_dlg_listen_tag_nall_s1_7209476/checkpoints/checkpoint_002000/consolidated/lora.safetensors}
[ -f "$TREES_TAR" ] && [ -f "$INIT_LORA" ] && [ -f "$SRC_CFG.train.jsonl" ] && [ -f "$SRC_CFG.train1.jsonl" ] || { echo "missing an input" >&2; exit 1; }
L="${TMPDIR:-/tmp}/wyi_ctx3f_s1_${SLURM_JOB_ID}"
mkdir -p "$L"
trap 'rm -rf "$L"' EXIT
tar -xf "$TREES_TAR" -C "$L"
T="$L/data/synth/trees_v1f"
[ -d "$T/data_stereo" ] || { echo "the tar does not hold data/synth/trees_v1f" >&2; exit 1; }
for side in me other; do
  python - "$T/train_tree_$side.jsonl" "$T" <<'PY'
import json, re, sys
p, root = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(p) if l.strip()]
for r in rows:
    r["path"] = root + "/data_stereo/" + r["path"].split("/data_stereo/", 1)[1]
open(p, "w").write("".join(json.dumps(r) + "\n" for r in rows))
print(p, len(rows), "rows, paths now under", root)
PY
done
python -I "$W/synth/scripts/make_state_tags.py" --work "$T" --dst "$L/trees_v1f_s" --token_next 1443 --trees "$W/synth/events/context_trees_v1_kept.jsonl"
TRAIN_SPEC="$SRC_CFG.train.jsonl:0.5,$SRC_CFG.train1.jsonl:0.5,$L/trees_v1f_s/train_tree_me.jsonl:1,$L/trees_v1f_s/train_tree_other.jsonl:1"
env NAME=lora_dlg_ctx3f_nall_s1 INIT_LORA="$INIT_LORA" STEPS=1500 CKPT_FREQ=1500 SEED=0 TAG=1 TAG_IDS=1019,850,1443 TAG_W=2 FW_OUT=0.1 \
    TRAIN="$TRAIN_SPEC" bash "$W/pace/slurm/lora_dialogue.sbatch"
echo CTX3F_S1_DONE
