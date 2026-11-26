#!/bin/bash
# Dialogue test (test set v2, design/dialogue_test.md), one chained job on one H100. PREPARED, NOT RUN: waits for the owner's go.
#   1. synth/scripts/tts_events.py --dialogue renders the user lines of the scripts (chatterbox venv): one cloned voice per script,
#      half male / half female from the first set's user speakers; lines already in the manifest are skipped; with a prefix
#      condition in CONDS (e.g. I1) its spoken-instruction line is rendered per script as well.
#   2. synth/scripts/render_dialogue.py lays the clips out: $DATA/<cond>/<arm>/<n>/{script.json, lines/*.wav}, every line at
#      LEVEL_DB active RMS (-16 dBFS, the first set's user level); then a tar of the set for the Gemini side.
#   3. pilot_R/scripts/run_moshi_offline.py --dialogue over the four arms (st_unrelated st_related int clean): the scheduler
#      (pilot_R/scripts/dialogue_sched.py) plays the lines one at a time and waits on Moshi's speech between them; writes
#      output.wav / input.wav / output_text.json / timeline.json per clip. Then pace/scripts/dialogue_asr_words.py (whisper words
#      into timeline.json, ASR_MODEL base.en) and pace/scripts/dialogue_checks.py (validity and
#      cost readings -> clip_checks.csv, checks.md). Wavs are KEPT by default (few clips; the labelling page wants the audio).
# Env (all optional): W, SCRIPTS ($W/synth/events/dialogue_pilot_v1.jsonl), SET (dlg_pilot_v1 -> $W/data/synth/$SET and
#   $W/runs/moshi_$SET_<cond>), CONDS ("default"; add prefix conditions of PREFIX_CONDS, e.g. "default I1"), PREFIX_CONDS,
#   LIMIT (first N scripts; also caps the Moshi pass at N clips per arm, ids in string order, the same ids in every arm), HOLD (H seconds between the answer onset and the event; default = script.json, 1.0 since the pilot), HOLDS ("0.5 1.0 2.0":
#   one Moshi pass per value on the same audio, runs/moshi_<SET>_<cond>_h<H>; the pilot sweeps H this way), MAX_WAIT (override of
#   the script.json wait cap), LEVEL_DB (-16),
#   TTS ($W/data/synth/tts_dialogue_v1), SKIP_TTS=1, SKIP_RENDER=1, TAR (1), KEEP_WAV (1), PACK_RAW (0; 1 = raw/ -> verified raw.tar, loose files removed), LORA (<ckpt>/consolidated; the run is
#   named runs/moshi_<SET>_<cond>_lora_<LORA_TAG>, LORA_TAG defaulting to the run directory's name),
#   ARMS (the scenario-1 arms, default "st_unrelated st_related int clean"; ARMS=none for the reply arms only), REPLY_ARMS (the six
#   scenario-2 arms, design section 8; NO_REPLY=1 leaves them out), NO_ASR=1 (skip the whisper words; the training-set passes need only
#   the text stream), EVENTS / INDEX (the speaker pool; the training set uses val_v0.jsonl + validation.jsonl), TTS_EXTRA (voice pool options),
#   LAYOUT_ARMS (arms to lay out when they differ from the arms Moshi runs; default = ARMS incl. the reply arms),
#   IDS (file of clip ids, one per line: only those scripts; the run name gets the file's stem, e.g. _seen60), RUN_TAG (extra
#   suffix of the run name), DUMP (dir: export the temporal transformer's hidden states per clip, DUMP/<arm>/<id>.npz; DUMP_LAYERS
#   "8,16,24,31", DUMP_FRAMES "-13,25" around event_start / event_end, DUMP_MODE tap | hooks; design section 17 B).
#   training-set data (step 2): cd $W/logs && SET=dlg_train_v1 SCRIPTS=$W/synth/events/dialogue_train_v1.jsonl TTS=$W/data/synth/tts_dialogue_train_v1 \
#     EVENTS=$W/synth/events/val_v0.jsonl INDEX=$W/data/behavior_sd/index/validation.jsonl \
#     TTS_EXTRA="--voice_pool index --exclude_voices $W/data/synth/tts_dialogue_v1/dialogue_voices.json --exclude_mode reference" \
#     LAYOUT_ARMS="st_unrelated st_related int clean st_unrelated+r_far st_related+r_far" ARMS="int clean" NO_REPLY=1 NO_ASR=1 TAR=0 \
#     sbatch -t 05:00:00 $W/pace/slurm/moshi_dialogue.sbatch
#     (the layout writes the six arms the builder reads, Moshi runs int and clean; then slurm/build_dialogue_train.sbatch, chained with
#     --dependency=afterok, assembles the training set with synth/scripts/build_dialogue_train.py on a CPU node)
#   unseen-voice subset: SET=dlg_v1_libri SCRIPTS=$W/synth/events/dialogue_v1_libri20.jsonl TTS=$W/data/synth/tts_dialogue_libri \
#     TTS_EXTRA="--voice_pool libri --libri_root $W/data/librispeech/LibriSpeech/dev-clean" sbatch $W/pace/slurm/moshi_dialogue.sbatch
#   scenario-2 pilot on the existing set: cd $W/logs && ARMS=none sbatch $W/pace/slurm/moshi_dialogue.sbatch   # TTS of the 24 replies,
#   re-layout (hold_s 1.0), Moshi over 6 x 12 = 72 clips, about 20 min
#   an adapter on the full set's default condition (the three LoRA mixes of the first set, task pool step 1 of 11/18):
#   cd $W/logs && SET=dlg_v1 SKIP_TTS=1 SKIP_RENDER=1 CONDS=default REPLY_ARMS="st_unrelated+r_far st_related+r_far" \
#     LORA=$W/runs/lora_both_v0_s0_6912039/checkpoints/checkpoint_002000/consolidated LORA_TAG=both sbatch -t 02:30:00 $W/pace/slurm/moshi_dialogue.sbatch
#   seen-script diagnostic (step-2 follow-up, design section 16): an adapter on 60 of its training scripts, six arms, from the
#   restored dlg_train_v1 layout: cd $W/logs && SET=dlg_train_v1 SKIP_TTS=1 SKIP_RENDER=1 CONDS=default LIMIT=60 KEEP_WAV=0 \
#     REPLY_ARMS="st_unrelated+r_far st_related+r_far" LORA=<run>/checkpoints/checkpoint_002000/consolidated LORA_TAG=dlg_balanced \
#     sbatch -t 02:30:00 $W/pace/slurm/moshi_dialogue.sbatch      # run dir runs/moshi_dlg_train_v1_default_first60_lora_<tag>; no LORA = base
#   pilot:  cd $W/logs && HOLDS="0.5 1.0 2.0" sbatch $W/pace/slurm/moshi_dialogue.sbatch   # 12 scripts x 4 arms x 3 H = 144 clips, about 35 min
#   gating test (design section 18, G1): GATE=1 runs three passes of base Moshi over the five event arms: A (plain; its tokens.npz
#   are the reference), B-ideal (--silence_event: the event line is fed as zeros, same schedule), B-online (--silence_event
#   --force_from <A>/raw: Moshi's own tokens during the event follow A's); run dirs runs/moshi_<SET>_<cond>_gate{A,B_ideal,B_online},
#   DUMP applies to pass A only:
#   cd $W/logs && SET=dlg_v1 SKIP_TTS=1 SKIP_RENDER=1 CONDS=default GATE=1 ARMS="st_unrelated st_related int" \
#     REPLY_ARMS="st_unrelated+r_far st_related+r_far" sbatch -p coe-gpu -w <good node> -t 04:00:00 $W/pace/slurm/moshi_dialogue.sbatch   # --exclude is replaced by the site plugin
#   unseen voices: the same with SET=dlg_v1_libri DUMP=$W/data/probe_gate/libri DUMP_LAYERS=16 -t 02:00:00 (layer-16 states of pass A,
#   scored by the frozen probe of section 17.3)
#   decision tag (design section 20): TAG_IDS="<me>,<other>" records P(tag) every step (free reading; run name suffix _tag);
#   TAG_WRITE=me | other | from writes a tag at event end + TAG_AT (-3) frames (from: per clip by TAG_FROM=<probe scores csv>, TAG_THR 0);
#   suffix _tagw_<me|other|from>. Usually with LORA=<lora_dlg_tag adapter>.
#   steering (design section 21, kanban P14): STEER_DIR=<.npy unit direction with a .json sidecar holding "gap"> STEER_ALPHA=<a>
#   STEER_TAG=<name for the run suffix, e.g. m4> [STEER_LAYER 16, STEER_TAIL 13 frames, STEER_SCALE auto]: alpha x gap x direction added
#   to layer 16's output from the event line's first frame to its end + 1 s, per clip; run dir runs/moshi_<SET>_<cond>_steer_<tag>, e.g.
#   SET=dlg_v1 SKIP_TTS=1 SKIP_RENDER=1 CONDS=default ARMS="int st_related" NO_REPLY=1 STEER_DIR=$W/pace/results/steer/moshi_L16_probe_dlg_v1.npy \
#     STEER_ALPHA=-4 STEER_TAG=m4 sbatch -p coe-gpu -c 4 -t 01:00:00 $W/pace/slurm/moshi_dialogue.sbatch
#   training additions v2 (design section 23): the 508 new scripts only (synth/events/dialogue_train_v2_new.jsonl), the v1 recipe above in
#   three jobs: PREP_ONLY=1 SKIP_RENDER=1 (TTS alone, about 2 h), then PREP_ONLY=1 SKIP_TTS=1 with LAYOUT_ARMS (layout alone), then the
#   Moshi pass of int + clean split by IDS=$W/configs/v2_shard{1,2,3}.txt (SKIP_TTS=1 SKIP_RENDER=1 NO_ASR=1 TAR=0; run dirs
#   runs/moshi_dlg_train_v2_default_v2_shard<k>, merged before build_listen_targets.py).
#   ambiguity pairs (design section 22, kanban P13): AMBIG=1 takes synth/events/ambiguity_v0_scripts.jsonl (build_ambiguity_scripts.py;
#   40 pairs, 200 lines), renders the user lines + the other person's line with the usual TTS step, lays the two arms out with
#   render_ambiguity.py (ctx_me / ctx_other; the event comes once the previous speaker is done and Moshi has been quiet 0.6 s) and
#   runs Moshi over them; SET ambig_v0, TTS $W/data/synth/tts_ambiguity_v0. Base with the layer-16 states, then the tagged adapter:
#   cd $W/logs && AMBIG=1 DUMP=$W/data/probe_ambig/base DUMP_LAYERS=16 sbatch -p coe-gpu -c 4 -t 02:00:00 $W/pace/slurm/moshi_dialogue.sbatch
#   cd $W/logs && AMBIG=1 SKIP_TTS=1 SKIP_RENDER=1 TAG_IDS=1019,850 LORA=<lora_dlg_listen_tag run>/checkpoints/checkpoint_002000/consolidated \
#     LORA_TAG=listen_tag sbatch -p coe-gpu -c 4 -t 01:30:00 $W/pace/slurm/moshi_dialogue.sbatch      # smoke: LIMIT=2
#SBATCH -J wyi-fd-moshi_dialogue
#SBATCH -o moshi_dialogue_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 01:00:00
W=${W:-$HOME/scratch/ece6256}
if [ "${AMBIG:-0}" = "1" ]; then                        # the ambiguity pairs (design section 22, kanban P13): own scripts, layout and arms
  SCRIPTS=${SCRIPTS:-$W/synth/events/ambiguity_v0_scripts.jsonl}
  SET=${SET:-ambig_v0}
  TTS=${TTS:-$W/data/synth/tts_ambiguity_v0}
  ARMS=${ARMS:-"ctx_me ctx_other"}
  NO_REPLY=1
  TAR=${TAR:-0}
fi
SCRIPTS=${SCRIPTS:-$W/synth/events/dialogue_pilot_v1.jsonl}
SET=${SET:-dlg_pilot_v1}
CONDS=${CONDS:-default}
PREFIX_CONDS=${PREFIX_CONDS:-$W/synth/configs/prefix_conds.json}
LIMIT=${LIMIT:-0}
LEVEL_DB=${LEVEL_DB:--16}
TTS=${TTS:-$W/data/synth/tts_dialogue_v1}
DATA=${DATA:-$W/data/synth/$SET}
REPLY_ARMS=${REPLY_ARMS:-"st_unrelated+r_far st_related+r_far st_unrelated+r_farloud st_related+r_farloud st_unrelated+r_near st_related+r_near"}
ARMS=${ARMS:-"st_unrelated st_related int clean"}
[ "$ARMS" = "none" ] && ARMS=""                       # ARMS=none: only the reply arms
[ "${NO_REPLY:-0}" != "1" ] && ARMS="$ARMS $REPLY_ARMS"   # design section 8: the other person answers the side-talk line
SUFFIX=""
[ "$LIMIT" != "0" ] && SUFFIX="_first$LIMIT"
LIM=""
[ "$LIMIT" != "0" ] && LIM="--limit $LIMIT"
IDS=${IDS:-}
if [ -n "$IDS" ]; then                                   # a clip-id list: only those scripts (run name gets the file's stem)
  [ -f "$IDS" ] || { echo "IDS=$IDS not found" >&2; exit 1; }
  LIM="$LIM --ids $IDS"; b=$(basename "$IDS"); SUFFIX="${SUFFIX}_${b%.*}"
fi
[ -n "${RUN_TAG:-}" ] && SUFFIX="${SUFFIX}_${RUN_TAG}"
DUMP_ARGS=""
if [ -n "${DUMP:-}" ]; then                              # hidden-state export (design section 17 B): DUMP/<arm>/<id>.npz
  DUMP_ARGS="--dump_hidden $DUMP --dump_layers ${DUMP_LAYERS:-8,16,24,31} --dump_frames=${DUMP_FRAMES:--13,25} --dump_mode ${DUMP_MODE:-tap}"
fi
TAG_ARGS=""
if [ -n "${TAG_IDS:-}" ]; then                            # decision tag readings (design section 20)
  TAG_ARGS="--tag_ids $TAG_IDS"
  SUFFIX="${SUFFIX}_tag"
  if [ -n "${TAG_WRITE:-}" ]; then
    TAG_ARGS="$TAG_ARGS --tag_write $TAG_WRITE --tag_at=${TAG_AT:--3} --tag_thr ${TAG_THR:-0}"
    [ "$TAG_WRITE" = "from" ] && TAG_ARGS="$TAG_ARGS --tag_from ${TAG_FROM:?TAG_WRITE=from needs TAG_FROM=<csv>}"
    SUFFIX="${SUFFIX}w_${TAG_WRITE}"
  fi
fi
STEER_ARGS=""
if [ -n "${STEER_DIR:-}" ]; then                          # steering (design section 21)
  [ -f "$STEER_DIR" ] && [ -f "${STEER_DIR%.npy}.json" ] || { echo "STEER_DIR=$STEER_DIR needs the .npy and its .json sidecar" >&2; exit 1; }
  STEER_ARGS="--steer_dir $STEER_DIR --steer_alpha ${STEER_ALPHA:?STEER_DIR needs STEER_ALPHA} --steer_scale ${STEER_SCALE:-auto} --steer_layer ${STEER_LAYER:-16} --steer_tail_frames ${STEER_TAIL:-13}"
  SUFFIX="${SUFFIX}_steer_${STEER_TAG:?STEER_DIR needs STEER_TAG}"
fi
HOLD_ARGS=""
[ -n "${HOLD:-}" ] && HOLD_ARGS="--hold_s $HOLD"
[ -n "${MAX_WAIT:-}" ] && HOLD_ARGS="$HOLD_ARGS --max_wait_s $MAX_WAIT"   # e.g. a layout whose script.json still says 12
LORA=${LORA:-}
LORA_ARGS=""
if [ -n "${HF_REPO:-}" ]; then                            # another Moshi-architecture checkpoint from the HF cache (design 41.1: kyutai/moshika-rl-seamless), base weights, no LoRA
  LORA_ARGS="--hf_repo $HF_REPO"
  SUFFIX="${SUFFIX}_${HF_TAG:-$(basename "$HF_REPO" | tr '-' '_')}"
fi
if [ -n "$LORA" ]; then
  [ -f "$LORA/lora.safetensors" ] && [ -f "$LORA/config.json" ] || { echo "LORA=$LORA has no lora.safetensors + config.json" >&2; exit 1; }
  LORA_ARGS="$LORA_ARGS --lora_weight $LORA/lora.safetensors --config_path $LORA/config.json"
  SUFFIX="${SUFFIX}_lora_${LORA_TAG:-$(basename "$(dirname "$(dirname "$(dirname "$LORA")")")")}"   # run name: runs/moshi_<SET>_<cond>_lora_<TAG>
fi
PC_CONDS=""
for c in $CONDS; do [ "$c" != "default" ] && PC_CONDS="$PC_CONDS $c"; done
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  SCRIPTS=$SCRIPTS SET=$SET CONDS=$CONDS LIMIT=$LIMIT HOLD=${HOLD:-script.json} LORA=${LORA:-none}"
echo "== quota used: $(quota)"
T0=$(date +%s)
for i in 1 2 3 4 5 6; do                       # the GPU check before any step: a node's card can be "busy or unavailable" (010-25-0, 011-28-0)
  "$W/envs/moshi-ft/bin/python" -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up (resubmit elsewhere)"; exit 3; }
done
EVENTS=${EVENTS:-$W/synth/events/test_v0.jsonl}
INDEX=${INDEX:-"$W/data/behavior_sd/index/test.jsonl $W/data/behavior_sd/index/validation.jsonl"}
TTS_EXTRA=${TTS_EXTRA:-}     # e.g. "--voice_pool index --exclude_voices $W/data/synth/tts_dialogue_v1/dialogue_voices.json --exclude_mode reference" (training set)
                             # or   "--voice_pool libri --libri_root $W/data/librispeech/LibriSpeech/dev-clean" (the unseen-voice subset)
[ -f "$SCRIPTS" ] || { echo "no scripts file $SCRIPTS" >&2; exit 1; }

if [ "${SKIP_TTS:-0}" != "1" ]; then
  echo "== 1. the user lines of $(grep -c '"id"' "$SCRIPTS") scripts (chatterbox; one cloned voice per script; lines already in the manifest are skipped) =="
  source "$W/envs/chatterbox/bin/activate"
  PC_ARGS=""
  [ -n "$PC_CONDS" ] && PC_ARGS="--prefix_conds $PREFIX_CONDS --conds $PC_CONDS"
  S=$(date +%s)
  python -I "$W/synth/scripts/tts_events.py" --events "$EVENTS" --index $INDEX --out "$TTS" --seed 0 --dialogue "$SCRIPTS" $PC_ARGS $TTS_EXTRA $LIM || exit 2
  echo "== tts wall: $(( $(date +%s) - S )) s; lines in the manifest: $(grep -c '"event_id"' "$TTS/manifest.jsonl")"
  deactivate
fi

source "$W/envs/moshi-ft/bin/activate"
if [ "${SKIP_RENDER:-0}" != "1" ]; then
  echo "== 2. lay out $CONDS into $DATA (level $LEVEL_DB dBFS) =="
  PC_ARGS=""
  [ -n "$PC_CONDS" ] && PC_ARGS="--prefix_conds $PREFIX_CONDS"
  S=$(date +%s)
  ARM_ARGS=""
  LAY="${LAYOUT_ARMS:-$ARMS}"                           # the arms laid out: LAYOUT_ARMS, else the arms this job runs (the full set of 11/18 had all ten)
  [ -n "$LAY" ] && ARM_ARGS="--arms $LAY"
  if [ "${AMBIG:-0}" = "1" ]; then
    python -I "$W/synth/scripts/render_ambiguity.py" --scripts "$SCRIPTS" --tts "$TTS/manifest.jsonl" --out "$DATA" --level_db "$LEVEL_DB" $LIM || exit 2
  else
    python -I "$W/synth/scripts/render_dialogue.py" --scripts "$SCRIPTS" --tts "$TTS/manifest.jsonl" --out "$DATA" --cond $CONDS $PC_ARGS --level_db "$LEVEL_DB" $ARM_ARGS $LIM || exit 2
  fi
  echo "== render wall: $(( $(date +%s) - S )) s; $(find "$DATA" -type f | wc -l) files, $(du -sh "$DATA" | cut -f1)"
  if [ "${TAR:-1}" = "1" ]; then
    tar -chf "$DATA.tar" -C "$(dirname "$DATA")" "$(basename "$DATA")"
    echo "== tar for the Gemini side: $DATA.tar  $(du -h "$DATA.tar" | cut -f1)  md5 $(md5sum "$DATA.tar" | cut -d' ' -f1)"
  fi
fi

if [ "${PREP_ONLY:-0}" = "1" ]; then                      # TTS and / or layout only (the v2 training additions, design section 23): no Moshi pass
  echo "== PREP_ONLY=1: stopping before the Moshi pass. quota used: $(quota)"; echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"; echo DIALOGUE_DONE; exit 0
fi
cd "$W/pilot_R/scripts"
for i in 1 2 3 4 5 6; do                       # a GPU just released by another job can report "busy or unavailable" for a while
  python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up (resubmit elsewhere)"; exit 3; }
done
GATES="_"
[ "${GATE:-0}" = "1" ] && GATES="${GATE_PASSES:-gateA gateB_ideal gateB_online}"   # the gating test's three passes (design section 18);
                                                                                  # GATE_PASSES="gateB_online" finishes one pass (done clips are skipped)
for c in $CONDS; do
for h in ${HOLDS:-_}; do
for g in $GATES; do
  HSUF=""; HARG=""
  [ "$h" != "_" ] && { HSUF="_h$h"; HARG="--hold_s $h"; }
  GSUF=""; GARG=""; GDUMP="$DUMP_ARGS"
  if [ "$g" != "_" ]; then
    GSUF="_$g"
    ARUN="$W/runs/moshi_${SET}_${c}${SUFFIX}${HSUF}_gateA"
    case "$g" in
      gateA) ;;
      gateB_ideal) GARG="--silence_event"; GDUMP="" ;;
      gateB_online) GARG="--silence_event --force_from $ARUN/raw"; GDUMP="" ;;
    esac
  fi
  RUN="$W/runs/moshi_${SET}_${c}${SUFFIX}${HSUF}${GSUF}"
  mkdir -p "$RUN"
  echo "== 3. Moshi over $c${HSUF:+ (H=$h)}${GSUF:+ [$g]} -> $RUN (arms: $ARMS; the scheduler waits on Moshi's speech between the lines) =="
  S=$(date +%s)
  python -I run_moshi_offline.py --dialogue --data_root "$DATA/$c" --out_root "$RUN/raw" --tasks $ARMS $HOLD_ARGS $HARG $LORA_ARGS $LIM $GDUMP $GARG $TAG_ARGS $STEER_ARGS || exit 2
  echo "== inference wall $c: $(( $(date +%s) - S )) s"
  if [ "${NO_ASR:-0}" != "1" ]; then
    echo "== ASR words (whisper base.en on output.wav, the Gemini side's aligner) =="
    python -I "$W/pace/scripts/dialogue_asr_words.py" --run_root "$RUN/raw" --arms $ARMS --device cuda --model "${ASR_MODEL:-base.en}" || echo "ASR step failed; the checks fall back to the text stream"
  fi
  echo "== validity checks and cost readings =="
  python -I "$W/pace/scripts/dialogue_checks.py" --run_root "$RUN/raw" --arms $ARMS --csv "$RUN/clip_checks.csv" --md "$RUN/checks.md" --show 2
  cp "$DATA/clips_$c.csv" "$RUN/"
  if [ "${KEEP_WAV:-1}" = "0" ]; then
    n=$(find "$RUN/raw" -name '*.wav' -type f -print -delete | wc -l)
    echo "== KEEP_WAV=0: deleted $n wav files under $RUN/raw"
  fi
  if [ "${PACK_RAW:-0}" = "1" ]; then                      # file-count quota (11/25): this job's own raw/ products go into one uncompressed
    echo "== PACK_RAW=1: raw/ -> raw.tar (verified entry by entry before the loose files go)"   # tar, verified, then the loose files are removed
    bash "$W/pace/scripts/pack_raw.sh" "$RUN" remove
  fi
  du -sh "$RUN"
done
done
done
echo "== quota used: $(quota)"
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
echo DIALOGUE_DONE
