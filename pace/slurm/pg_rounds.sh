#!/bin/bash
# Design 30.3 / 30.5, the policy-gradient branch: R rounds of { sample K rollouts per prefix with the current adapter -> score -> group
# advantages -> a few training steps of advantage-weighted likelihood with the scripted sources as the SFT anchor -> new adapter }.
# Runs on the ICE login node under nohup (the GPU work is sbatch --wait jobs; scoring and sample building are CPU steps here):
#   cd $W/logs && nohup bash $W/pace/slurm/pg_rounds.sh > pg_rounds_<tag>.log 2>&1 &
# env: TAG (run name, default pg_v1), START (<ckpt>/consolidated of round 0, default the nall s0 adapter), ROUNDS (8), N (64 prefixes per
#      class per round), K (4), STEPS (40 training steps per round), LR (2e-6), ADV (std | mean), PG_W (1.0), PG_AUDIO_W (1.0), PG_KL (0.0),
#      ANCHOR_W (1: weight of each scripted source against each rollout source), NODE (atl1-1-03-011-23-0), SEED (4242), DRY (1 = print only),
#      PAR (1: the three classes sample in three parallel jobs, scored here afterwards; 0: one job), KEEP_WAV (0: delete a round's sample wavs once
#      the next round's adapter exists; the json, scores and rollouts stay), STEPS2 (80: steps for the second half when the round-4 rule
#      fires: int and st words_free == 0 shares not below 3/4 of round 0's), MIN_FREE_GB (8: stop when the quota's free space is below
#      this at the start or at round 4), EVAL (1: six arms, 40 pairs and probe with the final adapter), PROBE_EXTRA (list of extra probe
#      pairs, default configs/roll_v1/probe_roll.jsonl)
# Every round r writes runs/<TAG>/r<r>/{rollouts,samples} and the adapter runs/lora_dlg_<TAG>_r<r>_s0_<job>; a round with no group
# signal in any class stops the loop. Reading rules: design 30.5 (the coordinator's).
set -u
W=${W:-$HOME/scratch/ece6256}; cd $W/logs || exit 1
TAG=${TAG:-pg_v1}; START=${START:-$W/runs/lora_dlg_listen_tag_nall_s0_7209023/checkpoints/checkpoint_002000/consolidated}
ROUNDS=${ROUNDS:-8}; N=${N:-64}; K=${K:-4}; STEPS=${STEPS:-40}; LR=${LR:-2e-6}; ADV=${ADV:-std}
PG_W=${PG_W:-1.0}; PG_AUDIO_W=${PG_AUDIO_W:-1.0}; PG_KL=${PG_KL:-0.0}; ANCHOR_W=${ANCHOR_W:-1}; NODE=${NODE:-atl1-1-03-011-23-0}; SEED=${SEED:-4242}; DRY=${DRY:-0}
PAR=${PAR:-1}; KEEP_WAV=${KEEP_WAV:-0}; STEPS2=${STEPS2:-80}; MIN_FREE_GB=${MIN_FREE_GB:-8}; EVAL=${EVAL:-1}; PROBE_EXTRA=${PROBE_EXTRA:-$W/configs/roll_v1/probe_roll.jsonl}
quota_free_gb() { lfs quota -u $USER /storage/ice1 | tail -1 | awk '{printf "%.1f", ($3 - $2) / 1048576}'; }
check_quota() { local f=$(quota_free_gb); log "quota free: $f GB"; awk -v f=$f -v m=$MIN_FREE_GB 'BEGIN{exit !(f < m)}' && { log "free space below $MIN_FREE_GB GB; stopping ($1)"; exit 9; }; }
D=$W/data/synth; R0=$W/runs/$TAG; mkdir -p $R0
LISTS_INT=$W/configs/v2_nall_int.jsonl; LISTS_ST=$W/configs/v2_nall_st.jsonl; LISTS_NOANS=$D/train_dlg_dpo2_v1/train_dpo_noans.jsonl
ANCHOR="$LISTS_INT:$ANCHOR_W,$LISTS_ST:$ANCHOR_W,$D/train_dlg_clean_v1/train_clean.jsonl:$ANCHOR_W"
COMMON="PAIRS=false FW_OUT=0.1 TAG=1 TAG_IDS=1019,850 TAG_W=5"
rule() { case $1 in int) echo "(tag_label == 'me') + (words_window > 0)";; st) echo "(tag_label == 'other') + (new_stretch_status == 'new')";; noans) echo "(words_window > 0)";; esac; }
log() { echo "$(date +%F_%T) [$TAG] $*"; }
source $W/envs/moshi-ft/bin/activate; export HF_HOME=$W/hf HF_HUB_OFFLINE=1 XDG_CACHE_HOME=$W/.cache PYTHONIOENCODING=utf-8
ADAPTER=$START
STEPS_NOW=$STEPS
check_quota start
log "start: adapter $ADAPTER, $ROUNDS rounds, $N prefixes x K=$K per class, $STEPS steps, lr $LR, adv $ADV, PG_W $PG_W audio $PG_AUDIO_W KL $PG_KL, anchor weight $ANCHOR_W"
for r in $(seq 0 $((ROUNDS - 1))); do
  RD=$R0/r$r; mkdir -p $RD/lists $RD/rollouts
  # 1. prefixes of this round (a fresh draw per round and class)
  for c in int st noans; do
    case $c in int) L=$LISTS_INT;; st) L=$LISTS_ST;; noans) L=$LISTS_NOANS;; esac
    python3 -c "
import json, random, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rng = random.Random(int(sys.argv[3]) + int(sys.argv[4])); sel = rng.sample(rows, min(int(sys.argv[2]), len(rows)))
open(sys.argv[5], 'w').write(''.join(json.dumps(x) + '\n' for x in sel))" $L $N $SEED $r $RD/lists/dpo_probe_$c.jsonl
  done
  # 2. sampling (one job, three classes)
  [ -f "$ADAPTER/lora.safetensors" ] || { log "no adapter at $ADAPTER; stopping"; exit 1; }
  log "round $r: sampling with $ADAPTER"
  [ "$DRY" = 1 ] && { log "DRY: would sbatch rollout_sample.sbatch"; continue; }
  if [ "$PAR" = 1 ]; then
    PIDS=""; JIDS=""
    for c in int st noans; do
      ( J=$(LORA=$ADAPTER TAG=${TAG}_r${r}_$c CLASSES=$c LISTS_DIR=$RD/lists LIMIT=0 K=$K OUT=$RD/rollouts SCORE=0 SEED=$((SEED + 1000 * r))           sbatch --parsable --wait -p coe-gpu -w $NODE -t 01:00:00 $W/pace/slurm/rollout_sample.sbatch); echo "$J" > $RD/sample_$c.job; echo "$(date +%F) $J pg_rounds $TAG round $r: sampling $c, $N x K=$K with $(basename $(dirname $(dirname $(dirname $ADAPTER))))" >> gate_jobs.txt ) &
      PIDS="$PIDS $!"
    done
    wait $PIDS
    for c in int st noans; do [ -d $RD/rollouts/$c ] || { log "no rollouts for $c (job $(cat $RD/sample_$c.job 2>/dev/null)); stopping"; exit 2; }; done
    python -I $W/pace/scripts/rollout_score.py --roots $RD/rollouts/int $RD/rollouts/st $RD/rollouts/noans --out $RD/rollouts/scores.csv --summary $RD/rollouts/summary.md --window 25 > $RD/score.log 2>&1 || { log "scoring failed"; exit 2; }
  else
    JS=$(LORA=$ADAPTER TAG=${TAG}_r$r CLASSES="int st noans" LISTS_DIR=$RD/lists LIMIT=0 K=$K OUT=$RD/rollouts SCORE=1 SEED=$((SEED + 1000 * r))       sbatch --parsable --wait -p coe-gpu -w $NODE -t 01:30:00 $W/pace/slurm/rollout_sample.sbatch) || { log "sampling job failed ($JS)"; exit 2; }
    echo "$(date +%F) $JS pg_rounds $TAG round $r: sampling $N x K=$K per class with $(basename $(dirname $(dirname $(dirname $ADAPTER))))" >> gate_jobs.txt
  fi
  [ -s $RD/rollouts/scores.csv ] || { log "no scores after sampling job $JS; stopping"; exit 2; }
  # round-4 rule (design 30.6): with round 4 scored, compare the int / st shares of rollouts without any word to round 0's
  if [ $r -eq 4 ]; then
    check_quota round4
    read -r I0 S0 <<<"$(python -I $W/pace/scripts/pg_round_summary.py --round 0 --scores $R0/r0/rollouts/scores.csv --json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["int_words_free0"], d["st_words_free0"])')"
    read -r I4 S4 <<<"$(python -I $W/pace/scripts/pg_round_summary.py --round 4 --scores $RD/rollouts/scores.csv --json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["int_words_free0"], d["st_words_free0"])')"
    if awk -v a=$I0 -v b=$I4 -v c=$S0 -v d=$S4 'BEGIN{exit !((b >= 0.75 * a) && (d >= 0.75 * c))}'; then STEPS_NOW=$STEPS2; VERDICT="neither below 3/4: steps $STEPS2 for rounds 4-7"; else VERDICT="at least one below 3/4: steps stay $STEPS"; fi
    log "round-4 rule: words_free==0 share int r0 $I0 -> r4 $I4, st r0 $S0 -> r4 $S4; $VERDICT"
  fi
  # 3. advantage-weighted samples
  TRAIN="$ANCHOR"; USED=0
  for c in int st noans; do
    python -I $W/pace/scripts/rollout_pg_samples.py --scores $RD/rollouts/scores.csv --roots $RD/rollouts/$c --cls $c --reward "$(rule $c)" --dst $RD/samples --adv $ADV > $RD/samples_$c.log 2>&1 || { log "pg samples $c failed"; exit 3; }
    n=$(wc -l < $RD/samples/train_pg_$c.jsonl); log "round $r $c: $n weighted samples; $(python3 -c "import json;s=json.load(open('$RD/samples/pg_${c}_summary.json'));print(s['stats'], s['reward_distribution'])")"
    [ "$n" -gt 0 ] && { TRAIN="$RD/samples/train_pg_$c.jsonl:1,$TRAIN"; USED=$((USED + n)); }
  done
  [ "$USED" -gt 0 ] || { log "round $r: no group signal in any class; stopping"; exit 0; }
  # 4. a few training steps from the current adapter
  NAME=lora_dlg_${TAG}_r$r
  JT=$(env $COMMON PG=1 PG_W=$PG_W PG_AUDIO_W=$PG_AUDIO_W PG_KL=$PG_KL SEED=0 NAME=$NAME INIT_LORA=$ADAPTER/lora.safetensors TRAIN=$TRAIN STEPS=$STEPS_NOW CKPT_FREQ=$STEPS_NOW LR=$LR \
    sbatch --parsable --wait -p coe-gpu -w $NODE -c 8 -t 00:45:00 $W/pace/slurm/lora_dialogue.sbatch) || { log "training job failed ($JT)"; exit 4; }
  echo "$(date +%F) $JT pg_rounds $TAG round $r: $STEPS_NOW PG steps on $USED weighted samples + anchor from $(basename $(dirname $(dirname $(dirname $ADAPTER))))" >> gate_jobs.txt
  NEW=$(ls -d $W/runs/${NAME}_s0_$JT/checkpoints/checkpoint_*/consolidated 2>/dev/null | tail -1)
  [ -f "$NEW/lora.safetensors" ] || { log "no adapter written by $JT; stopping"; exit 4; }
  python3 - $W/runs/${NAME}_s0_$JT/metrics.train.jsonl <<'PY'
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for k in ("loss", "pg_loss", "pg_text_lp", "pg_audio_lp", "pg_kl", "pg_adv_abs", "pg_samples", "tag_p_correct"):
    v = [r[k] for r in rows if k in r and r[k] == r[k]]
    if v: print(f"   {k}: first {v[0]:.4f} last {v[-1]:.4f} mean {statistics.mean(v):.4f}")
PY
  python -I $W/pace/scripts/pg_round_summary.py --round $r --adapter $(basename $(dirname $(dirname $(dirname $NEW)))) --scores $RD/rollouts/scores.csv --samples $RD/samples --metrics $W/runs/${NAME}_s0_$JT/metrics.train.jsonl --out $R0/rounds.csv | cut -c1-600
  if [ "$KEEP_WAV" = 0 ]; then rm -f $RD/samples/data_stereo/*.wav; log "round $r: its weighted-sample wavs removed (json, scores, rollouts kept)"; fi
  ADAPTER=$NEW
  log "round $r done: adapter $ADAPTER"
done
log "all rounds done; final adapter $ADAPTER"
echo "$ADAPTER" > $R0/final_adapter.txt
if [ "$EVAL" = 1 ]; then
  ETAG=${TAG}_nall_s0
  JE=$(SET=dlg_v1 SKIP_TTS=1 SKIP_RENDER=1 CONDS=default ARMS="st_unrelated st_related int clean" REPLY_ARMS="st_unrelated+r_far st_related+r_far" TAG_IDS=1019,850 LORA=$ADAPTER LORA_TAG=$ETAG \
    sbatch --parsable -p coe-gpu -w $NODE -c 8 -t 02:30:00 $W/pace/slurm/moshi_dialogue.sbatch)
  JP=$(AMBIG=1 SKIP_TTS=1 SKIP_RENDER=1 TAG_IDS=1019,850 LORA=$ADAPTER LORA_TAG=$ETAG sbatch --parsable -p coe-gpu -w $NODE -c 4 -t 00:45:00 $W/pace/slurm/moshi_dialogue.sbatch)
  PL="$W/configs/dpo_probe_int.jsonl:1,$W/configs/dpo_probe_st.jsonl:1,$W/configs/dpo_probe_noans.jsonl:1"; [ -s "$PROBE_EXTRA" ] && PL="$PL,$PROBE_EXTRA:1"
  JQ=$(env $COMMON DPO=1 SEED=0 NAME=lora_dlg_dpo_probe_$ETAG INIT_LORA=$ADAPTER/lora.safetensors TRAIN=$PL STEPS=1 CKPT_FREQ=1 sbatch --parsable -p coe-gpu -w $NODE -c 8 -t 00:30:00 $W/pace/slurm/lora_dialogue.sbatch)
  log "evaluation submitted: six arms $JE, 40 pairs $JP, probe $JQ (tag $ETAG)"
  printf "%s\n" "design 30.6 eval: six arms, $ETAG $(date +%F_%T) $JE" "design 30.6 eval: 40 ambiguity pairs x 2 arms, $ETAG $(date +%F_%T) $JP" "design 30.6 probe: 600 pairs + $PROBE_EXTRA, $ETAG $(date +%F_%T) $JQ" >> gate_jobs.txt
  echo "eval $JE pairs $JP probe $JQ" > $R0/eval_jobs.txt
fi
