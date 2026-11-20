#!/bin/bash
# Smoke of the steering intervention (design/dialogue_test.md section 21): pace/scripts/b4_steer_smoke.py on three clips, about 3 min
# on one H100; the four alpha runs are submitted only if it passes.
#   cd $W/logs && sbatch -p coe-gpu -c 4 $W/pace/slurm/b4_steer_smoke.sbatch
# Env: W, SET (dlg_v1), DIR (the direction .npy), REF (gateA tokens of the clips), CLIPS, ALPHAS ("-4 4").
#SBATCH -J wyi-fd-b4_steer_smoke
#SBATCH -o b4_steer_smoke_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 00:25:00
W=${W:-$HOME/scratch/ece6256}
SET=${SET:-dlg_v1}
DIR=${DIR:-$W/pace/results/steer/moshi_L16_probe_dlg_v1.npy}
REF=${REF:-$W/data/b4_ref}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
for i in 1 2 3 4 5 6; do
  python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up"; exit 3; }
done
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  DIR=$DIR"
T0=$(date +%s)
python -I "$W/pace/scripts/b4_steer_smoke.py" --data_root "$W/data/synth/$SET/default" --ref "$REF" --out "$W/runs/b4_steer_smoke" \
    --steer_dir "$DIR" --alphas ${ALPHAS:--4 4} --clips ${CLIPS:-int/1 int/2 st_related/1}
rc=$?
echo "== exit $rc after $(( $(date +%s) - T0 )) s"
[ -f "$W/runs/b4_steer_smoke/report.md" ] && cat "$W/runs/b4_steer_smoke/report.md"
if [ $rc -eq 0 ]; then echo B4_SMOKE_PASS; else echo B4_SMOKE_FAIL; fi
exit $rc
