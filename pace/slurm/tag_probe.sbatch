#!/bin/bash
# Decision-tag probe of an adapter on training samples (pace/scripts/tag_probe.py; design 41.2 / 41.4). Env: LORA=<ckpt>/consolidated,
# LISTS="a.jsonl b.jsonl ...", OUT=$W/runs/tag_probe_<tag>/probe, PER_LIST (50).
#   cd $W/logs && LORA=... LISTS="..." OUT=... sbatch -p coe-gpu -c 4 -t 00:40:00 $W/pace/slurm/tag_probe.sbatch
#SBATCH -J wyi-fd-tag_probe
#SBATCH -o tag_probe_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=48G
#SBATCH -t 00:40:00
W=${W:-$HOME/scratch/ece6256}
: "${LORA:?LORA=<ckpt>/consolidated}"; : "${LISTS:?LISTS=...}"; : "${OUT:?OUT=...}"
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
if ! command -v module >/dev/null 2>&1; then for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done; fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  LORA=$LORA OUT=$OUT PER_LIST=${PER_LIST:-50}"
mkdir -p "$(dirname "$OUT")"
S=$(date +%s)
python -I "$W/pace/scripts/tag_probe.py" --lora "$LORA" --lists $LISTS --per_list "${PER_LIST:-50}" --out "$OUT" --finetune_dir "$W/moshi-finetune" ${EXTRA:-} || exit 2
echo "== probe wall: $(( $(date +%s) - S )) s"
echo TAG_PROBE_DONE
