#!/bin/bash
# Design section 32.1: record the written "I can't ..." sentences with Moshi on the no-reply side-talk training prefixes
# (pace/scripts/decline_generate.py: forced text, free audio, Whisper check), then assemble the training targets
# (synth/scripts/build_decline_targets.py --check). No training here.
#
# env: LORA (<ckpt>/consolidated; required: the weights that voice the sentence, normally the training start), LIST ($W/configs/v2_nall_st.jsonl),
#      TABLE ($W/synth/events/decline_v1.jsonl), N (300; 0 = all 913), SEED (42), OUT ($W/runs/decline_gen_v1), DST ($W/data/synth/train_dlg_decline_v1),
#      WER_MAX (0.2), FLOOR_FRAMES (25), PACE (3), TAIL_FRAMES (12), K (5 recordings per sentence), MIN_IF (0), HEAD_FLOOR (1), ASR_MODEL (small.en: decides), ASR_REF (base.en: kept in the json), LIMIT (0),
#      OVERWRITE (0), BUILD (1: build the targets after the ASR check), KINDS (all), TAG_OTHER (850: the token at the tag frame), TRIM_HEAD (0)
#   smoke:  LORA=... N=10 MIN_IF=3 OUT=$W/runs/decline_gen_smoke DST=$W/data/synth/_decline_smoke sbatch -t 00:20:00 -w <node> $W/pace/slurm/decline_generate.sbatch
#   300:    LORA=... sbatch -t 01:30:00 -w <node> $W/pace/slurm/decline_generate.sbatch
#SBATCH -J wyi-fd-decline_generate
#SBATCH -o decline_generate_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 01:30:00
set -u
W=${W:-$HOME/scratch/ece6256}
LORA=${LORA:?LORA=<ckpt>/consolidated is required}
[ -f "$LORA/lora.safetensors" ] && [ -f "$LORA/config.json" ] || { echo "LORA=$LORA has no lora.safetensors + config.json" >&2; exit 1; }
LIST=${LIST:-$W/configs/v2_nall_st.jsonl}; TABLE=${TABLE:-$W/synth/events/decline_v1.jsonl}; N=${N:-300}; SEED=${SEED:-42}
OUT=${OUT:-$W/runs/decline_gen_v1}; DST=${DST:-$W/data/synth/train_dlg_decline_v1}; WER_MAX=${WER_MAX:-0.2}
FLOOR_FRAMES=${FLOOR_FRAMES:-25}; PACE=${PACE:-3}; TAIL_FRAMES=${TAIL_FRAMES:-12}; LIMIT=${LIMIT:-0}; OVERWRITE=${OVERWRITE:-0}; BUILD=${BUILD:-1}
K=${K:-5}; MIN_IF=${MIN_IF:-0}; HEAD_FLOOR=${HEAD_FLOOR:-1}; ASR_MODEL=${ASR_MODEL:-small.en}; ASR_REF=${ASR_REF:-base.en}
KINDS=${KINDS:-}; TAG_OTHER=${TAG_OTHER:-850}; TRIM_HEAD=${TRIM_HEAD:-0}; RETRY_FAILED=${RETRY_FAILED:-0}   # design 41.6 tree recordings: KINDS=tree TAG_OTHER=1019 (the "me" tag) FLOOR_FRAMES=1 K=3 TRIM_HEAD=1 BUILD=0
KA=""; [ -n "$KINDS" ] && KA="--kinds $KINDS"
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  LORA=$LORA LIST=$LIST TABLE=$TABLE N=$N SEED=$SEED OUT=$OUT DST=$DST WER_MAX=$WER_MAX LIMIT=$LIMIT"
echo "== quota used: $(quota)"
T0=$(date +%s)
for i in 1 2 3 4 5 6; do
  python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up (resubmit elsewhere)"; exit 3; }
done
OW=""; [ "$OVERWRITE" = "1" ] && OW="--overwrite"
LIM=""; [ "$LIMIT" != "0" ] && LIM="--limit $LIMIT"
echo "== 1. generate + ASR check -> $OUT =="
python -I "$W/pace/scripts/decline_generate.py" --list "$LIST" --table "$TABLE" --n "$N" --seed "$SEED" --out "$OUT" \
    --lora_weight "$LORA/lora.safetensors" --config_path "$LORA/config.json" --finetune_dir "$W/moshi-finetune" \
    --floor_frames "$FLOOR_FRAMES" --pace "$PACE" --tail_frames "$TAIL_FRAMES" --wer_max "$WER_MAX" --k "$K" --min_if "$MIN_IF" --head_floor_frames "$HEAD_FLOOR" --asr_model "$ASR_MODEL" --asr_model_ref "$ASR_REF" --tag_other "$TAG_OTHER" --trim_head "$TRIM_HEAD" --retry_failed "$RETRY_FAILED" --device cuda $KA $LIM $OW || exit 2
echo "== generation wall: $(( $(date +%s) - T0 )) s"
if [ "$BUILD" = "1" ]; then
  echo "== 2. targets -> $DST (with --check) =="
  python -I "$W/synth/scripts/build_decline_targets.py" --gen "$OUT" --list "$LIST" --dst "$DST" --floor_frames "$FLOOR_FRAMES" \
      --check --finetune_dir "$W/moshi-finetune" || { echo "== TARGET CHECK FAILED"; exit 4; }
fi
echo "== quota used: $(quota)"
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
echo DECLINE_DONE
