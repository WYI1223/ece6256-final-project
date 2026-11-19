#!/bin/bash
# G2 of the gating line (design/dialogue_test.md section 18.4): teacher-forced forward over training samples, the probability
# of the real text token at the frames right after the event line (event_end + k), interruption against side-talk samples,
# for base Moshi and the balanced and frame-weighted adapters (pace/scripts/g2_decision_frames.py). About 10 min on one H100.
# Needs the samples and adapters on ICE (restored from the local archive when they were deleted):
#   data/synth/train_dlg_v1/data_stereo/<id>.{wav,json} of the selected rows, runs/lora_dlg_{balanced_s0_7166889,fw01_s0_7169713}/
#   checkpoints/checkpoint_002000/consolidated/{lora.safetensors,config.json}.
#   cd $W/logs && sbatch -p coe-gpu -w <good node> $W/pace/slurm/g2_decision_frames.sbatch   # --exclude is replaced by the site plugin
# Env: W, N_PER_CLASS (100), DUR (the trainer's duration_sec, 60), K0 (-4), K1 (12).
#SBATCH -J wyi-fd-g2_decision_frames
#SBATCH -o g2_decision_frames_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 00:40:00
W=${W:-$HOME/scratch/ece6256}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  N_PER_CLASS=${N_PER_CLASS:-100} DUR=${DUR:-60}"
T0=$(date +%s)
for i in 1 2 3 4 5 6; do                       # a GPU just released by the previous job can still report "busy or unavailable" for a while
  python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up"; exit 3; }
done
python -I "$W/pace/scripts/g2_decision_frames.py" \
    --lists "$W/configs/lora_dlg_fw01_s0_7169713.train.jsonl" "$W/configs/lora_dlg_fw01_s0_7169713.train1.jsonl" \
    --n_per_class "${N_PER_CLASS:-100}" --duration_sec "${DUR:-60}" --k0 "${K0:--4}" --k1 "${K1:-12}" \
    --models base=base balanced="$W/runs/lora_dlg_balanced_s0_7166889/checkpoints/checkpoint_002000/consolidated" \
             fw01="$W/runs/lora_dlg_fw01_s0_7169713/checkpoints/checkpoint_002000/consolidated" \
    --finetune_dir "$W/moshi-finetune" --out "$W/pace/results/dialogue/train_v1/decision_frames"
rc=$?
echo "== exit $rc after $(( $(date +%s) - T0 )) s"
[ -f "$W/pace/results/dialogue/train_v1/decision_frames.md" ] && cat "$W/pace/results/dialogue/train_v1/decision_frames.md"
[ $rc -eq 0 ] && echo G2_DONE
exit $rc
