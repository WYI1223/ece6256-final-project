#!/bin/bash
# Design 42b, one chained job on one H100: (1) the 42b samples from the DAgger collection tars, built on node-local disk
# (pace/scripts/ctx42b_samples.py decodes the sampled codes; only the summary goes to scratch); (2) 1,000 steps of SFT through
# pace/slurm/lora_dialogue.sbatch run as a script in this job: ctx3f's two main-data lists (interruptions 0.5, side-talk 0.5) + the 42b
# should-answer leaves 1 + should-not leaves 1, three tags at weight 2, FW_OUT 0.1 (the main data; the 42b samples carry frame_w);
# (3) the dev gate's run (probe 2, plain runs) of the trained adapter, packed into one tar.
# Env: NAME (lora_dlg_ctx4d_nall_s0), INIT_LORA (the start's lora.safetensors), RUN_TARS (space-separated collection tars), STEPS (1000),
# PROBE (1), MAIN_CFG ($W/configs/lora_dlg_ctx3f_nall_s0_7367165), CLIPS_TAR, SAMPLE_EXTRA (e.g. --no_balance for a smoke), NO_CKPT.
#   cd $W/logs && NAME=lora_dlg_ctx4d_nall_s0 INIT_LORA=<start>/lora.safetensors RUN_TARS="..." sbatch -p coe-gpu -w <good node> -t 03:00:00 $W/pace/slurm/ctx42b_train.sbatch
#SBATCH -J wyi-fd-ctx42b-train
#SBATCH -o ctx42b_train_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 03:00:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
NAME=${NAME:?NAME}; INIT_LORA=${INIT_LORA:?INIT_LORA}; RUN_TARS=${RUN_TARS:?RUN_TARS}
STEPS=${STEPS:-1000}; PROBE=${PROBE:-1}; MAIN_CFG=${MAIN_CFG:-$W/configs/lora_dlg_ctx3f_nall_s0_7367165}
CLIPS_TAR=${CLIPS_TAR:-$W/data/synth/ctx42_clips.tar}
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: $SLURM_JOB_ID  $(date)  NAME=$NAME INIT_LORA=$INIT_LORA STEPS=$STEPS"
echo "== quota used: $(quota)"
[ -f "$INIT_LORA" ] && [ -f "$MAIN_CFG.train.jsonl" ] && [ -f "$MAIN_CFG.train1.jsonl" ] || { echo "missing an input" >&2; exit 1; }
L="${TMPDIR:-/tmp}/wyi_ctx42b_${SLURM_JOB_ID}"
mkdir -p "$L/runs"
trap 'rm -rf "$L"' EXIT
tar -xf "$CLIPS_TAR" -C "$L" ctx42_clips/train ctx42_clips/probe
ROOTS=""; i=0
for t in $RUN_TARS; do mkdir -p "$L/runs/$i"; tar -xf "$t" -C "$L/runs/$i"; ROOTS="$ROOTS $L/runs/$i/out"; i=$((i + 1)); done
echo "== 1. 42b samples from $i collection tars"
S=$(date +%s)
python -I "$W/pace/scripts/ctx42b_samples.py" --runs $ROOTS --clips "$L/ctx42_clips/train" --dst "$L/samples" ${SAMPLE_EXTRA:-}
echo "== samples wall: $(( $(date +%s) - S )) s"
mkdir -p "$W/runs/ctx42"
cp "$L/samples/samples_summary.json" "$W/runs/ctx42/${NAME}_samples_summary_${SLURM_JOB_ID}.json"
[ -s "$L/samples/train_ctx42b_me.jsonl" ] && [ -s "$L/samples/train_ctx42b_other.jsonl" ] || { echo "no samples" >&2; exit 5; }
TRAIN_SPEC="$MAIN_CFG.train.jsonl:0.5,$MAIN_CFG.train1.jsonl:0.5,$L/samples/train_ctx42b_me.jsonl:1,$L/samples/train_ctx42b_other.jsonl:1"
echo "== 2. SFT, $STEPS steps"
env NAME="$NAME" INIT_LORA="$INIT_LORA" STEPS="$STEPS" CKPT_FREQ="$STEPS" SEED=0 TAG=1 TAG_IDS=1019,850,1443 TAG_W=2 FW_OUT=0.1 \
    TRAIN="$TRAIN_SPEC" bash "$W/pace/slurm/lora_dialogue.sbatch"
RUN="$W/runs/${NAME}_s0_${SLURM_JOB_ID}"
if [ "${NO_CKPT:-0}" = "1" ]; then echo "== NO_CKPT=1 (smoke): no adapter, no probe"; echo CTX42B_TRAIN_DONE; exit 0; fi
CK=$(printf "%s/checkpoints/checkpoint_%06d/consolidated" "$RUN" "$STEPS")
[ -f "$CK/lora.safetensors" ] || { echo "no adapter at $CK" >&2; exit 7; }
echo "== adapter: $CK ($(du -sh "$CK" | cut -f1))"
if [ "$PROBE" = "1" ]; then
  echo "== 3. dev gate run (probe 2, plain runs)"
  python -I "$W/pace/scripts/ctx_branch_rollouts.py" --data_root "$L/ctx42_clips/probe" --out "$L/probe_out" --k 0 --lora_weight "$CK/lora.safetensors" --config_path "$CK/config.json"
  TARF="$W/runs/ctx42/${NAME}_probe_${SLURM_JOB_ID}.tar"
  tar -cf "$TARF" -C "$L" probe_out
  echo "== packed $(tar -tf "$TARF" | grep -vc '/$') files -> $TARF ($(du -h "$TARF" | cut -f1))"
fi
echo "== quota used: $(quota)"
echo CTX42B_TRAIN_DONE
