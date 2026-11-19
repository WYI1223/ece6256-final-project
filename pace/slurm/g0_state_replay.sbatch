#!/bin/bash
# G0 of the gating test (design/dialogue_test.md section 18): can Moshi's streaming state be saved and restored (rollback to
# the event start and replay = the online form of gating), and does rollback-replay give the same tokens as re-running the
# clip with the event line silenced (the offline form G1 uses)? pace/scripts/g0_state_replay.py on three clips of the full
# set, about 5 min on one H100. G1 is submitted only if this passes.
#   cd $W/logs && sbatch -p coe-gpu -w <good node> $W/pace/slurm/g0_state_replay.sbatch   # --exclude is replaced by the site plugin
# Env: W, SET (dlg_v1), CLIPS ("int/1 int/2 st_related/1").
#SBATCH -J wyi-fd-g0_state_replay
#SBATCH -o g0_state_replay_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 00:25:00
W=${W:-$HOME/scratch/ece6256}
SET=${SET:-dlg_v1}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  SET=$SET CLIPS=${CLIPS:-int/1 int/2 st_related/1}"
T0=$(date +%s)
python -I "$W/pace/scripts/g0_state_replay.py" --data_root "$W/data/synth/$SET/default" --out "$W/runs/g0_state_replay" \
    --clips ${CLIPS:-int/1 int/2 st_related/1}
rc=$?
echo "== exit $rc after $(( $(date +%s) - T0 )) s"
[ -f "$W/runs/g0_state_replay/report.md" ] && cat "$W/runs/g0_state_replay/report.md"
if [ $rc -eq 0 ]; then echo G0_PASS; else echo G0_FAIL; fi
exit $rc
