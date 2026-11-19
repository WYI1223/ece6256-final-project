#!/bin/bash
# Step 2 of the dialogue test (design/dialogue_test.md section 12): assemble the LoRA training set from the training-set data job
# (moshi_dialogue.sbatch with SET=dlg_train_v1: the layout of six arms and base Moshi's clean and int passes). CPU only, no GPU.
# Submit from $W/logs, chained on the data job:
#   sbatch --dependency=afterok:<data job> --kill-on-invalid-dep=yes $W/pace/slurm/build_dialogue_train.sbatch
# Env: W, SET (dlg_train_v1), COND (default), OUT ($W/data/synth/train_dlg_v1), DUR (60), EXTRA (further build_dialogue_train.py args).
#SBATCH -J wyi-fd-build_dlg_train
#SBATCH -o build_dlg_train_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 01:30:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
SET=${SET:-dlg_train_v1}; COND=${COND:-default}; OUT=${OUT:-$W/data/synth/train_dlg_v1}; DUR=${DUR:-60}
RUN="$W/runs/moshi_${SET}_${COND}/raw"
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  set=$W/data/synth/$SET/$COND  run=$RUN  out=$OUT  dur=$DUR"
echo "== quota used: $(quota)"
[ -d "$RUN/clean" ] && [ -d "$RUN/int" ] || { echo "no clean/ and int/ under $RUN" >&2; exit 1; }
echo "== clean clips: $(ls "$RUN/clean" | wc -l)  int clips: $(ls "$RUN/int" | wc -l)  layout arms: $(ls "$W/data/synth/$SET/$COND" | tr '\n' ' ')"
S=$(date +%s)
python -I "$W/synth/scripts/build_dialogue_train.py" --set "$W/data/synth/$SET/$COND" --run "$RUN" --out "$OUT" --duration_sec "$DUR" ${EXTRA:-}
echo "== build wall: $(( $(date +%s) - S )) s"
echo "== samples: $(wc -l < "$OUT/train.jsonl")  $(du -sh "$OUT" | cut -f1)"
head -40 "$OUT/build_summary.md"
echo "== quota used: $(quota)"
echo BUILD_DONE
