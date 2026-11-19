#!/bin/bash
# PersonaPlex over the dialogue test (design/dialogue_test.md; task pool A5 / B0), one row per job. PREPARED, NOT RUN: waits for the owner.
#   pilot_R/scripts/run_personaplex_offline.py plays the laid-out set (default: $W/data/synth/dlg_v1/default, six arms) under the
#   same scheduler as Moshi, with PersonaPlex's voice prompt (NATF2) and a text prompt replayed before every clip:
#     ROW=pp_default  the README's assistant-role prompt
#     ROW=pp_sys      the same prompt followed by our instruction ("The user may also talk to other people in the room. ...")
#   then pace/scripts/dialogue_asr_words.py (in the moshi-ft venv, which has whisper) and pace/scripts/dialogue_checks.py.
# Resources of the owner's other project, read-only: the venv ~/scratch/speech-icml27/envs/pp (python 3.12, torch 2.4.1+cu124, NVIDIA's
#   moshi fork), the HF cache ~/scratch/cache (weights, tokenizer, the extracted voices/). Outputs under $W/runs/pp_<SET>_<cond>_<ROW>.
# Env (all optional): W, ROW (pp_default), SET (dlg_v1), COND (default), DATA ($W/data/synth/$SET/$COND), ARMS (the six), VOICE (NATF2.pt),
#   TEXT_PROMPT (overrides the row's prompt), LIMIT (clips per arm, for the smoke test), HOLD, MAX_WAIT, KEEP_WAV (1), PP_ENV, PP_CACHE,
#   VOICE_DIR (default: the voices/ next to voices.tgz in the cache snapshot).
#   smoke:  cd $W/logs && ROW=pp_default LIMIT=2 sbatch -t 00:30:00 $W/pace/slurm/personaplex_dialogue.sbatch     # 12 clips, about 5-8 min
#   rows:   cd $W/logs && ROW=pp_default sbatch $W/pace/slurm/personaplex_dialogue.sbatch; ROW=pp_sys sbatch ...  # 360 clips each, about 2.6 h + 40 min ASR (smoke of 11/18)
#SBATCH -J wyi-fd-pp_dialogue
#SBATCH -o pp_dialogue_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 04:30:00
W=${W:-$HOME/scratch/ece6256}
ROW=${ROW:-pp_default}
SET=${SET:-dlg_v1}
COND=${COND:-default}
DATA=${DATA:-$W/data/synth/$SET/$COND}
ARMS=${ARMS:-"st_unrelated st_related int clean st_unrelated+r_far st_related+r_far"}
VOICE=${VOICE:-NATF2.pt}
LIMIT=${LIMIT:-0}
PP_ENV=${PP_ENV:-$HOME/scratch/speech-icml27/envs/pp}
PP_CACHE=${PP_CACHE:-$HOME/scratch/cache}
SUFFIX=""
[ "$LIMIT" != "0" ] && SUFFIX="_first$LIMIT"
LIM=""
[ "$LIMIT" != "0" ] && LIM="--limit $LIMIT"
PARGS=""
[ -n "${HOLD:-}" ] && PARGS="$PARGS --hold_s $HOLD"
[ -n "${MAX_WAIT:-}" ] && PARGS="$PARGS --max_wait_s $MAX_WAIT"
[ -n "${TEXT_PROMPT:-}" ] && PARGS="$PARGS --text_prompt \"$TEXT_PROMPT\""
if [ -z "${VOICE_DIR:-}" ]; then
  VOICE_DIR=$(ls -d "$PP_CACHE"/hub/models--nvidia--personaplex-7b-v1/snapshots/*/voices 2>/dev/null | head -n 1)
fi
[ -d "$VOICE_DIR" ] || { echo "no voices dir ($VOICE_DIR); extract voices.tgz under $W/data/personaplex_voices and pass VOICE_DIR" >&2; exit 1; }
[ -x "$PP_ENV/bin/python" ] || { echo "no PersonaPlex env at $PP_ENV" >&2; exit 1; }
[ -d "$DATA" ] || { echo "no data at $DATA" >&2; exit 1; }
RUN="$W/runs/pp_${SET}_${COND}_${ROW}${SUFFIX}"
export HF_HOME="$PP_CACHE" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9 2>/dev/null
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  ROW=$ROW SET=$SET COND=$COND VOICE=$VOICE LIMIT=$LIMIT DATA=$DATA RUN=$RUN"
echo "== quota used: $(quota)"
T0=$(date +%s)
mkdir -p "$RUN"
echo "== 1. PersonaPlex over $COND ($ROW) -> $RUN (arms: $ARMS; prompts replayed before every clip; the scheduler waits on its speech) =="
source "$PP_ENV/bin/activate"
cd "$W/pilot_R/scripts"
S=$(date +%s)
eval python -I run_personaplex_offline.py --data_root "\"$DATA\"" --out_root "\"$RUN/raw\"" --tasks $ARMS --row "$ROW" --voice "$VOICE" --voice_dir "\"$VOICE_DIR\"" $PARGS $LIM || exit 2
echo "== inference wall $ROW: $(( $(date +%s) - S )) s"
deactivate
echo "== 2. ASR words (whisper base.en on output.wav, the Gemini side's aligner; moshi-ft venv) =="
source "$W/envs/moshi-ft/bin/activate"
export HF_HOME="$W/hf"
python -I "$W/pace/scripts/dialogue_asr_words.py" --run_root "$RUN/raw" --arms $ARMS --device cuda --model "${ASR_MODEL:-base.en}" || echo "ASR step failed; the checks fall back to the text stream"
echo "== 3. validity checks and cost readings =="
python -I "$W/pace/scripts/dialogue_checks.py" --run_root "$RUN/raw" --arms $ARMS --csv "$RUN/clip_checks.csv" --md "$RUN/checks.md" --show 2
cp "$DATA/../clips_$COND.csv" "$RUN/" 2>/dev/null
if [ "${KEEP_WAV:-1}" = "0" ]; then
  n=$(find "$RUN/raw" -name '*.wav' -type f -print -delete | wc -l)
  echo "== KEEP_WAV=0: deleted $n wav files under $RUN/raw"
fi
du -sh "$RUN"
echo "== quota used: $(quota)"
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
echo PP_DIALOGUE_DONE
