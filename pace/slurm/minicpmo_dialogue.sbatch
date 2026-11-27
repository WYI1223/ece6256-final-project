#!/bin/bash
# MiniCPM-o 4.5 (openbmb/MiniCPM-o-4_5, full-duplex mode) over the 85 ambiguity pairs (design/dialogue_test.md 38.5), one row per job.
#   pilot_R/scripts/run_minicpmo_duplex.py plays the laid-out set (default $W/data/synth/ambig_v1/default, arms ctx_me ctx_other) under
#   the same scheduler as Moshi, one duplex unit per 1 s of user audio (the model card's as_duplex / prepare / streaming_prefill /
#   streaming_generate, its default sampling), unit k's audio placed from k + 1 s; then pace/scripts/dialogue_asr_words.py (moshi-ft
#   venv, whisper base.en) and pace/scripts/dialogue_checks.py.
#     ROW=minicpmo_default  the official demo's English audio-duplex prompt, reference voice assets/HT_ref_audio.wav
#     ROW=minicpmo_sys      the same prompt followed by the sentence of Gemini's sys / PersonaPlex's pp_sys
# Env (all optional): W, ROW, SET (ambig_v1), COND (default), DATA ($W/data/synth/$SET/$COND), ARMS ("ctx_me ctx_other"), LIMIT (clips
#   per arm, smoke test), MODEL_DIR (the pinned snapshot under $W/hf), MENV ($W/envs/minicpmo, pace/setup_minicpmo_env.sh), PLACE
#   (official | queue), KEEP_WAV (1), PACK_RAW (0; 1 = raw/ -> verified raw.tar, loose files removed), RUN_TAG.
#   Another checkpoint of the same architecture (model_type minicpmo): MODEL_DIR=<its snapshot> REV=<its revision> TAG=<run-name prefix>
#   SYSTEM_NAME=<repo id> REF_AUDIO=<voice wav> [SYS_PROMPT=<its own prompt>]; internlm/Sage-Interaction (design 38.6) runs with
#   FLAVOR=sage SAGE_DEMO=<the official repo's demo/> ROW=sage_default | sage_sys TAG=sage REF_AUDIO=$W/data/voices/minicpmo45_HT_ref_audio.wav.
#   smoke: cd $W/logs && ROW=minicpmo_default LIMIT=2 sbatch -t 00:40:00 $W/pace/slurm/minicpmo_dialogue.sbatch
#   rows:  cd $W/logs && ROW=minicpmo_default IDS=$W/configs/ambig_v1_half1.txt sbatch -t 05:00:00 $W/pace/slurm/minicpmo_dialogue.sbatch (+ half2, + sys)
#   --exclude is replaced by the site plugin (11/27: a job with --exclude=atl1-1-03-011-28-0 still landed there); to avoid the node pin
#   one with -p coe-gpu -w <node>; a job on a node without CUDA stops at the check below (exit 3) within about 2 min
#SBATCH -J wyi-fd-minicpmo_dialogue
#SBATCH -o minicpmo_dialogue_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=96G
#SBATCH -t 03:30:00
W=${W:-$HOME/scratch/ece6256}
ROW=${ROW:-minicpmo_default}
SET=${SET:-ambig_v1}
COND=${COND:-default}
DATA=${DATA:-$W/data/synth/$SET/$COND}
ARMS=${ARMS:-"ctx_me ctx_other"}
LIMIT=${LIMIT:-0}
REV=${REV:-fb09628e98b1f55d8d5b863e0eccfcdd11bff499}
MODEL_DIR=${MODEL_DIR:-$W/hf/hub/models--openbmb--MiniCPM-o-4_5/snapshots/$REV}
TAG=${TAG:-minicpmo45}
SYSTEM_NAME=${SYSTEM_NAME:-openbmb/MiniCPM-o-4_5}
MENV=${MENV:-$W/envs/minicpmo}
PLACE=${PLACE:-official}
SUFFIX=""
[ "$LIMIT" != "0" ] && SUFFIX="_first$LIMIT"
[ -n "${RUN_TAG:-}" ] && SUFFIX="${SUFFIX}_${RUN_TAG}"
LIM=""
[ "$LIMIT" != "0" ] && LIM="--limit $LIMIT"
XARGS=()
# the official demo's English audio-duplex voice (design 38.5, after the smoke test); REF_AUDIO="" falls back to the model card's
# assets/HT_ref_audio.wav inside MODEL_DIR
REF_AUDIO=${REF_AUDIO-$W/data/voices/minicpmo_demo_ref_en_dlc_1.wav}
[ -n "$REF_AUDIO" ] && XARGS+=(--ref_audio "$REF_AUDIO")
[ -n "${SYS_PROMPT:-}" ] && XARGS+=(--system_prompt "$SYS_PROMPT")
FLAVOR=${FLAVOR:-minicpmo}                         # sage: Sage-Interaction's demo model side (design 38.6), needs SAGE_DEMO=<its demo/ dir>
XARGS+=(--flavor "$FLAVOR")
[ -n "${SAGE_DEMO:-}" ] && XARGS+=(--sage_demo_dir "$SAGE_DEMO")
[ -n "${USE_CACHE:-}" ] && XARGS+=(--use_cache "$USE_CACHE")   # config | true (Sage's config.json says use_cache false; design 38.6)
# IDS=<file of clip ids>: only those clips, same run dir (two jobs per row split the pairs; the job finishing last transcribes what is
# left and writes the checks over every clip in the run dir)
[ -n "${IDS:-}" ] && XARGS+=(--ids "$IDS")
[ -d "$MODEL_DIR" ] || { echo "no model snapshot at $MODEL_DIR" >&2; exit 1; }
[ -x "$MENV/bin/python" ] || { echo "no MiniCPM-o env at $MENV (pace/setup_minicpmo_env.sh)" >&2; exit 1; }
[ -d "$DATA" ] || { echo "no data at $DATA" >&2; exit 1; }
RUN="$W/runs/${TAG}_${SET}_${COND}_${ROW}${SUFFIX}"
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1                   # ICE file-count quota: no __pycache__ (python -I ignores this, hence -B below)
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9 2>/dev/null
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  ROW=$ROW SET=$SET COND=$COND LIMIT=$LIMIT PLACE=$PLACE DATA=$DATA RUN=$RUN"
echo "== quota used: $(quota)"
T0=$(date +%s)
for i in 1 2 3 4 5 6; do                       # the GPU check before any step (a node's card can be "busy or unavailable": 011-28-0)
  "$MENV/bin/python" -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up (resubmit elsewhere)"; exit 3; }
done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$RUN"
echo "== 1. MiniCPM-o 4.5 duplex over $COND ($ROW) -> $RUN (arms: $ARMS; one unit per second; the scheduler waits on its played audio) =="
cd "$W/pilot_R/scripts"
S=$(date +%s)
"$MENV/bin/python" -I -B run_minicpmo_duplex.py --model_dir "$MODEL_DIR" --revision "$REV" --system_name "$SYSTEM_NAME" --data_root "$DATA" \
  --out_root "$RUN/raw" --tasks $ARMS --row "$ROW" --place "$PLACE" "${XARGS[@]}" $LIM || exit 2
echo "== inference wall $ROW: $(( $(date +%s) - S )) s"
echo "== 2. ASR words (whisper base.en on output.wav, the Gemini side's aligner; moshi-ft venv) =="
source "$W/envs/moshi-ft/bin/activate"
python -I -B "$W/pace/scripts/dialogue_asr_words.py" --run_root "$RUN/raw" --arms $ARMS --device cuda --model "${ASR_MODEL:-base.en}" || echo "ASR step failed; the checks fall back to the text stream"
echo "== 3. validity checks and cost readings =="
python -I -B "$W/pace/scripts/dialogue_checks.py" --run_root "$RUN/raw" --arms $ARMS --csv "$RUN/clip_checks.csv" --md "$RUN/checks.md" --show 2
cp "$DATA/../clips_$COND.csv" "$RUN/" 2>/dev/null
deactivate
if [ "${KEEP_WAV:-1}" = "0" ]; then
  n=$(find "$RUN/raw" -name '*.wav' -type f -print -delete | wc -l)
  echo "== KEEP_WAV=0: deleted $n wav files under $RUN/raw"
fi
if [ "${PACK_RAW:-0}" = "1" ]; then
  echo "== PACK_RAW=1: raw/ -> raw.tar (verified entry by entry before the loose files go)"
  bash "$W/pace/scripts/pack_raw.sh" "$RUN" remove
fi
du -sh "$RUN"
echo "== quota used: $(quota)"
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
echo MINICPMO_DIALOGUE_DONE
