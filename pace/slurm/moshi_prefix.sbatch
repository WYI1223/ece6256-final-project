#!/bin/bash
# Task pool A3, the spoken instruction before the question (design/task_pool.md A3): one chained job, one H100, three steps.
#   1. synth/scripts/tts_events.py --prefix_conds renders the prefix lines of the conditions in CONDS (chatterbox venv;
#      synth/configs/prefix_conds.json: I1 = the Gemini system instruction in the first person and I0 = the neutral sentence,
#      both per event in the user's cloned voice; a 'ref' voice condition such as the I2 draft is rendered once from its
#      reference audio). Lines already in the manifest are skipped (about 20 min for 2 x 126 lines).
#   2. synth/scripts/render_set.py --format fdbp --cond I1 and I0 into $DATA (CPU, a few minutes): pad -> prefix -> GAP ->
#      the original fdb_test_v0 clip (same question, same event draws); one shared clean clip per event and condition.
#      Then a tar of the set with the clean-clip symlinks dereferenced ($DATA.tar) for the Gemini row (run from a laptop,
#      gemini/scripts/gemini_live_run.py --data_root <unpacked>/I1 and /I0, no system instruction).
#   3. Moshi over both conditions: the arms and the shared clean clip (pilot_R/scripts/run_moshi_offline.py, the same seed and
#      sampling as every other run), the clean outputs linked into the arm dirs, transcripts cut to the question for the
#      judge (full ones kept), VAD metrics, the clip checks (scripts/clarify_pilot_check.py, prefix mode); wavs deleted.
# Chained into one job because of the per-user limits on submitted jobs and running GPU-minutes.
#   pilot:  cd $W/logs && LIMIT=10 sbatch $W/pace/slurm/moshi_prefix.sbatch                 # 17 min on 11/17; runs/moshi_prefix_<cond>_pilot10
#   full:   cd $W/logs && CONDS="I1 I0 I2" sbatch $W/pace/slurm/moshi_prefix.sbatch          # about 3 h: TTS 30 min, render 5 min, Moshi 3 x 45 min
# After the TTS step the job compares the median rendered length of the conditions named in DUR_CHECK (default "I1 I0"): if the medians
# differ by more than MAX_DUR_DIFF seconds (1.0) it stops before rendering and inference (the owner wants the two prefixes matched in
# length); FORCE=1 runs on regardless.
# Env (all optional): W (scratch root, default ~/scratch/ece6256), LIMIT (first N events, 0 = all 126), GAP (seconds between the
#   prefix and the question, 3.0), DATA (default $W/data/synth/fdbp_test_v0, or fdbp_test_v0_gap<GAP> when GAP is not 3.0),
#   CONDS ("I1 I0"; any names of PREFIX_CONDS), PREFIX_CONDS (default $W/synth/configs/prefix_conds.json), DUR_CHECK ("I1 I0"),
#   MAX_DUR_DIFF (1.0), FORCE (0), SKIP_TTS=1 (lines
#   already rendered), SKIP_RENDER=1 (reuse $DATA), TAR=0 (no tar), KEEP_WAV=1 (keep the
#   wavs), LORA (<ckpt>/consolidated, optional). Rerunning skips nothing on the Moshi side (run_moshi_offline.py does: clips
#   with an output.wav are skipped unless --overwrite), so a job killed by the quota can be resubmitted as is.
#SBATCH -J wyi-fd-moshi_prefix
#SBATCH -o moshi_prefix_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
LIMIT=${LIMIT:-0}
GAP=${GAP:-3.0}
CONDS=${CONDS:-"I1 I0"}
PREFIX_CONDS=${PREFIX_CONDS:-$W/synth/configs/prefix_conds.json}
SUFFIX=""
[ "$LIMIT" != "0" ] && SUFFIX="_pilot$LIMIT"
if [ -z "${DATA:-}" ]; then
  DATA="$W/data/synth/fdbp_test_v0"
  [ "$GAP" != "3.0" ] && DATA="${DATA}_gap$GAP"
fi
ARMS="st_near_plain int_near"
LORA=${LORA:-}
LORA_ARGS=""
if [ -n "$LORA" ]; then
  [ -f "$LORA/lora.safetensors" ] && [ -f "$LORA/config.json" ] || { echo "LORA=$LORA has no lora.safetensors + config.json" >&2; exit 1; }
  LORA_ARGS="--lora_weight $LORA/lora.safetensors --config_path $LORA/config.json"
fi
LIM=""
[ "$LIMIT" != "0" ] && LIM="--limit $LIMIT"
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== node: $(hostname)  job: ${SLURM_JOB_ID:-local}  $(date)  LIMIT=$LIMIT GAP=$GAP CONDS=$CONDS DATA=$DATA LORA=${LORA:-none}"
echo "== quota used: $(quota)"
T0=$(date +%s)
EVENTS="$W/synth/events/test_v0.jsonl"
INDEX="$W/data/behavior_sd/index/test.jsonl $W/data/behavior_sd/index/validation.jsonl"
TTS="$W/data/synth/tts_test_v0"

if [ "${SKIP_TTS:-0}" != "1" ]; then
  echo "== 1. the prefix lines of $CONDS ($PREFIX_CONDS; chatterbox; lines already in the manifest are skipped) =="
  source "$W/envs/chatterbox/bin/activate"
  python -I "$W/synth/scripts/tts_events.py" --events "$EVENTS" --index $INDEX --out "$TTS" --seed 0 --prefix_conds "$PREFIX_CONDS" --conds $CONDS --ref_root "$W" $LIM
  echo "== tts wall: $(( $(date +%s) - T0 )) s; prefix lines in the manifest: $(grep -c '"lead_i' "$TTS/manifest.jsonl")"
fi
echo "== rendered length of the prefix lines (median s per condition; DUR_CHECK=${DUR_CHECK:-I1 I0}, MAX_DUR_DIFF=${MAX_DUR_DIFF:-1.0}) =="
python3 - "$PREFIX_CONDS" "$TTS/manifest.jsonl" "${DUR_CHECK:-I1 I0}" "${MAX_DUR_DIFF:-1.0}" <<'PY' || { [ "${FORCE:-0}" = "1" ] && echo "== FORCE=1: going on" || { echo "== stopping before the render: the prefixes differ in length; fix the wording in $PREFIX_CONDS (new key) or rerun with FORCE=1"; exit 3; }; }
import json, statistics, sys
cfg = {k: v for k, v in json.load(open(sys.argv[1], encoding="utf-8")).items() if not k.startswith("_")}
rows = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
med = {}
for c, v in cfg.items():
    d = [r["dur"] for r in rows if r["key"] == v["key"]]
    if d:
        med[c] = statistics.median(d)
        print(f"  {c} ({v['key']}, voice {v.get('voice', 'same')}): {len(d)} lines, median {med[c]:.1f} s, range {min(d):.1f}-{max(d):.1f} s")
check = [c for c in sys.argv[3].split() if c in med]
if len(check) >= 2:
    gap = max(med[c] for c in check) - min(med[c] for c in check)
    print(f"  {' vs '.join(check)}: medians differ by {gap:.1f} s (limit {float(sys.argv[4]):.1f} s)")
    sys.exit(0 if gap <= float(sys.argv[4]) else 1)
PY

source "$W/envs/moshi-ft/bin/activate"
if [ "${SKIP_RENDER:-0}" != "1" ]; then
  echo "== 2. render I1 / I0 into $DATA (prefix gap $GAP s) =="
  S=$(date +%s)
  for c in $CONDS; do
    python -I "$W/synth/scripts/render_set.py" --format fdbp --prefix_conds "$PREFIX_CONDS" --cond "$c" --prefix_gap "$GAP" --events "$EVENTS" --index $INDEX \
      --tts "$TTS/manifest.jsonl" --libri "$W/data/librispeech/LibriSpeech/dev-clean" --out "$DATA" $LIM | tail -4
  done
  echo "== render wall: $(( $(date +%s) - S )) s; $(find "$DATA" -type f | wc -l) files, $(du -sh "$DATA" | cut -f1)"
  if [ "${TAR:-1}" = "1" ]; then
    tar -chf "$DATA.tar" -C "$(dirname "$DATA")" "$(basename "$DATA")"
    echo "== tar for the Gemini row (clean clips dereferenced): $DATA.tar  $(du -h "$DATA.tar" | cut -f1)  md5 $(md5sum "$DATA.tar" | cut -d' ' -f1)"
  fi
fi

cd "$W/pilot_R/scripts"
for c in $CONDS; do
  RUN="$W/runs/moshi_prefix_${c}${SUFFIX}"
  mkdir -p "$RUN"
  echo "== 3. Moshi over $c -> $RUN =="
  S=$(date +%s)
  python -I run_moshi_offline.py --data_root "$DATA/$c" --out_root "$RUN/raw" --tasks $ARMS clean --prefix "" --limit "$LIMIT" $LORA_ARGS
  echo "== inference wall $c: $(( $(date +%s) - S )) s"
  for arm in $ARMS; do
    for d in "$RUN/raw/$arm"/*/; do
      n=$(basename "$d")
      [ -f "$RUN/raw/clean/$n/output.wav" ] || continue
      ln -sfn "../../clean/$n/output.wav" "$d/clean_output.wav"
      ln -sfn "../../clean/$n/output_text.json" "$d/clean_output_text.json"
    done
  done
  echo "== transcripts (cut to the question for the judge; full ones kept) =="
  python -I "$W/pace/scripts/moshi_text_to_fdb_json.py" "$RUN/raw" --tasks $ARMS --cut_to_q2
  echo "== VAD timing metrics on the event =="
  python -I "$W/pace/scripts/vad_metrics.py" --run_root "$RUN/raw" --tasks $ARMS --out "$RUN/vad_metrics_raw.csv" --quiet
  echo "== clip checks (talking at Q, during / after the prefix, mid-utterance at the event) =="
  python -I "$W/pace/scripts/clarify_pilot_check.py" --run_root "$RUN/raw" --vad "$RUN/vad_metrics_raw.csv" --prefix_conds "$PREFIX_CONDS" --show 4 --csv "$RUN/clip_checks.csv"
  cp "$DATA/clips_$c.csv" "$RUN/"
  if [ "${KEEP_WAV:-0}" = "0" ]; then
    n=$(find "$RUN/raw" -name '*.wav' -type f -print -delete | wc -l)
    echo "== KEEP_WAV=0: deleted $n wav files under $RUN/raw"
  fi
  du -sh "$RUN"
done
echo "== quota used: $(quota)"
echo "== done: $(date)  total $(( $(date +%s) - T0 )) s"
echo PREFIX_DONE
