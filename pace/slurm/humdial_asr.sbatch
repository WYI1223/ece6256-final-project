#!/bin/bash
# HumDial-FDBench English test (design 40.3 / 40.12): the official transcript step (Parakeet TDT 0.6B v2, as
# evaluation/get_transcript/infer_en.py, plus the Speech-Directed-to-Others second-step crops) via pace/scripts/humdial_asr.py.
#   cd $W/logs && INPUTS=1 RUNS="humdial_en_base humdial_en_cap2_nall_s0 ..." sbatch -p coe-gpu -w <node> $W/pace/slurm/humdial_asr.sbatch
# Env: INPUTS (1 = also the shared input transcripts -> runs/humdial_en_inputs/asr), RUNS (run names under runs/), DATA, LIMIT, SUBSETS.
#SBATCH -J wyi-fd-humdial_asr
#SBATCH -o humdial_asr_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=48G
#SBATCH -t 02:00:00
set -uo pipefail
W=${W:-$HOME/scratch/ece6256}
DATA=${DATA:-$W/data/humdial_fdbench/en_test}
RUNS=${RUNS:-}
INPUTS=${INPUTS:-0}
LIMIT=${LIMIT:-0}
SUBSETS=${SUBSETS:-"talk_to_others others_talk_to_user_after others_talk_to_user_before ask"}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=${SLURM_TMPDIR:-/tmp}
if ! command -v module >/dev/null 2>&1; then for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done; fi
module load python/3.11.9
source "$W/envs/nemo/bin/activate"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  INPUTS=$INPUTS RUNS=$RUNS LIMIT=$LIMIT"
ARGS=()
INPUTS_DIR=${INPUTS_DIR:-$W/runs/humdial_en_inputs/asr}
[ "$INPUTS" = 1 ] && ARGS+=(--inputs "$INPUTS_DIR")
if [ -n "$RUNS" ]; then ARGS+=(--run); for R in $RUNS; do ARGS+=("$W/runs/$R"); done; fi
T0=$(date +%s)
python -I -B "$W/pace/scripts/humdial_asr.py" --data "$DATA" --subsets $SUBSETS --limit "$LIMIT" "${ARGS[@]}" 2> "$W/logs/humdial_asr_${SLURM_JOB_ID:-local}.err"
RC=$?
echo "== exit $RC, wall $(( $(date +%s) - T0 )) s (stderr in logs/humdial_asr_${SLURM_JOB_ID:-local}.err)"
exit $RC
