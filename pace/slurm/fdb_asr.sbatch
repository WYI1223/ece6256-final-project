#!/bin/bash
# Full-Duplex-Bench v1.5, official transcript step: pilot_R/fdb/v1_v1.5/get_transcript/asr.py (nvidia/parakeet-tdt-0.6b-v2, NeMo) on
# output.wav and clean_output.wav of every clip of the run dirs given in RUNS (space-separated run names under runs/), one H100.
# The json files from Moshi's text stream (moshi_text_to_fdb_json.py) are kept aside as output.textstream.json / clean_output.textstream.json.
#   cd ~/scratch/ece6256/logs && RUNS="moshi_fdb15_base moshi_fdb15_nall_s0" sbatch -p coe-gpu -w <node> $W/pace/slurm/fdb_asr.sbatch
#SBATCH -J wyi-fd-fdb_asr
#SBATCH -o fdb_asr_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=48G
#SBATCH -t 03:00:00
set -u
W=${W:-$HOME/scratch/ece6256}
RUNS=${RUNS:?RUNS=<run names under runs/>}
TASKS=${TASKS:-"talking_to_other background_speech user_backchannel user_interruption"}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 TMPDIR=$W/.tmp
if ! command -v module >/dev/null 2>&1; then for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done; fi
module load python/3.11.9
source "$W/envs/nemo/bin/activate"
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  RUNS=$RUNS"
cd "$W/pilot_R/fdb/v1_v1.5/get_transcript" || exit 1
T0=$(date +%s)
for R in $RUNS; do
  for t in $TASKS; do
    D="$W/runs/$R/raw/$t"
    [ -d "$D" ] || { echo "no $D"; continue; }
    for f in output clean_output; do
      for c in "$D"/*/; do [ -f "$c/$f.json" ] && [ ! -f "$c/$f.textstream.json" ] && mv "$c/$f.json" "$c/$f.textstream.json"; done
      S=$(date +%s)
      python -I asr.py --root_dir "$D" --task default --audio_name $f.wav > /dev/null 2> "$W/logs/fdb_asr_${SLURM_JOB_ID:-local}_${R}_${t}_$f.err" || echo "ASR FAILED $R $t $f (see the .err)"
      echo "== $R $t $f: $(ls "$D"/*/$f.json 2>/dev/null | wc -l) json in $(( $(date +%s) - S )) s"
    done
  done
done
echo "== done $(date), total $(( $(date +%s) - T0 )) s"
echo FDB_ASR_DONE
