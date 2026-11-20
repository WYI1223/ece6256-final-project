#!/bin/bash
# Whisper transcripts of the event lines of the full set (60 scripts x 3 lines) and the unseen-voice subset (20 x 3), whole and cut
# at 75% (pace/scripts/event_line_asr.py; review round 1, the cascade baseline). A few minutes on one GPU.
#   cd $W/logs && sbatch -p coe-gpu -c 4 $W/pace/slurm/event_line_asr.sbatch
# Env (optional): W, SETS ("dlg_v1=$W/data/synth/dlg_v1/default dlg_v1_libri=$W/data/synth/dlg_v1_libri/default"), OUT, CUT (0.75), ASR_MODEL (base.en).
#SBATCH -J wyi-fd-event_asr
#SBATCH -o event_asr_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=32G
#SBATCH -t 00:20:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
SETS=${SETS:-"dlg_v1=$W/data/synth/dlg_v1/default dlg_v1_libri=$W/data/synth/dlg_v1_libri/default"}
OUT=${OUT:-$W/pace/results/dialogue/event_asr/event_lines_asr.csv}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  SETS=$SETS OUT=$OUT"
for i in 1 2 3 4 5 6; do
  python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up (resubmit elsewhere)"; exit 3; }
done
SET_ARGS=""
for s in $SETS; do SET_ARGS="$SET_ARGS --set $s"; done
python -I "$W/pace/scripts/event_line_asr.py" $SET_ARGS --arms int st_unrelated st_related --out "$OUT" --model "${ASR_MODEL:-base.en}" --device cuda --cut "${CUT:-0.75}"
echo "== done: $(date)"
echo EVENT_ASR_DONE
