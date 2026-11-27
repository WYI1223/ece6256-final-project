#!/bin/bash
# LoRA fine-tuning of Moshiko-7B on the dialogue test's step-2 set (synth/scripts/build_dialogue_train.py), one H100, PACE-ICE.
# PREPARED, NOT RUN: waits for the owner. Submit from $W/logs, e.g.
#   PAIRS=true  NAME=lora_dlg_pairs  TRAIN=$W/data/synth/train_dlg_v1/train.jsonl sbatch $W/pace/slurm/lora_dialogue.sbatch
#   PAIRS=false NAME=lora_dlg_random TRAIN=$W/data/synth/train_dlg_v1/train.jsonl sbatch $W/pace/slurm/lora_dialogue.sbatch
#   smoke (memory check, 10 steps): STEPS=10 CKPT_FREQ=10 NAME=lora_dlg_smoke PAIRS=true TRAIN=... sbatch -t 00:30:00 ...
#   balanced random batches (half interruption, half side-talk; design 11/18 night): two sources with sampling weights,
#   PAIRS=false NAME=lora_dlg_balanced TRAIN="$W/data/synth/train_dlg_v1/train_int.jsonl:1,$W/data/synth/train_dlg_v1/train_st.jsonl:1" sbatch ...
#   frame-weighted loss (step-2 follow-up, design section 16; pace/patches/moshi_finetune_frame_weights.py): FW_OUT = weight of the
#   frames outside [event start - FW_PRE s, max(event end, reply end) + FW_POST s] (1 = off, the default; FW_PRE 1.0, FW_POST 5.0), e.g.
#   PAIRS=false NAME=lora_dlg_fw01 FW_OUT=0.1 TRAIN="<the balanced sources>" sbatch ...     (FW_OUT=0: loss only inside the window)
#   The samples' <id>.json need "event" times (synth/scripts/add_event_times.py once per set); the job checks and stops otherwise.
#   decision tag (design section 20, task pool B5; pace/patches/moshi_finetune_tag_frames.py): TAG=1 makes the "tag" frame of each
#   sample's json take the tag token (synth/scripts/add_tag_frames.py writes a tagged copy of the set, train lists included), TAG_W = text
#   loss weight of the tag tokens (1), TAG_IDS="<me>,<other>" (for the weight and the tag_loss / tag_prob log), e.g.
#   PAIRS=false NAME=lora_dlg_tag FW_OUT=0.1 TAG=1 TAG_IDS=1019,850 TRAIN="$W/data/synth/train_dlg_v1_tag/train_int.jsonl:1,$W/data/synth/train_dlg_v1_tag/train_st.jsonl:1" sbatch ...
#   resume-frame text weight (design/roadmap.md A; pace/patches/moshi_finetune_resume_weights.py): RES_W = text-loss weight of the first
#   RES_K (6) frames from each sample's listen.resume_s (the rearranged set only), e.g. NAME=lora_dlg_listen_tag_w1 TAG=1 TAG_IDS=1019,850
#   TAG_W=5 RES_W=5 RES_K=6 FW_OUT=0.1 TRAIN="<train_dlg_v1_listen lists>" sbatch ...; the log reads resume_prob_int / resume_prob_st.
#   policy gradient (design 30.3 / 30.5; pace/patches/moshi_finetune_pg.py): PG=1 with a source of rollout samples (pace/scripts/rollout_pg_samples.py; json "pg")
#   beside the scripted sources (the SFT anchor); PG_W (1.0), PG_AUDIO_W (1.0), PG_KL (0.0: beta of the k3 KL to the stored sampling log-probs), PG_FRAMES (25).
#   DPO stage (design section 27.2; pace/patches/moshi_finetune_dpo.py): INIT_LORA=<stage-1 lora.safetensors> DPO=1 with the lists of
#   synth/scripts/build_dpo_pairs.py (rows carry "neg"); DPO_BETA (0.1), DPO_FRAMES (25), DPO_W (1.0; 0 = the SFT-only control on the
#   same sampling, no second forward), SFT_W (1.0), DPO_REF=<dpo_ref.json> (empty with DPO_W > 0: the reference pass alone, the job
#   writes <run>/dpo_ref.json and stops; STEPS=1 then). E.g. the reference pass: NAME=lora_dlg_dpo_ref INIT_LORA=$L DPO=1 STEPS=1 TAG=1
#   TAG_IDS=1019,850 TAG_W=5 FW_OUT=0.1 TRAIN="<dpo int list>:1,<dpo st list>:1" sbatch -t 01:00:00 ...; training: NAME=lora_dlg_dpo_nall
#   INIT_LORA=$L DPO=1 DPO_REF=<run>/dpo_ref.json STEPS=1000 CKPT_FREQ=1000 ...; control: NAME=lora_dlg_sft2_nall INIT_LORA=$L DPO=1 DPO_W=0 ...
# Env: TRAIN (required; one jsonl, or a comma-separated list of <jsonl>[:<weight>] sources the way moshi-finetune's train_data takes
# them: every source shuffled per epoch on its own, each sample drawn from a source with probability weight / sum; PAIRS=true takes
# one source), NAME, PAIRS (true | false; true applies pace/patches/moshi_finetune_pairs.py to the moshi-finetune checkout
# once), EVAL, STEPS (2000), BATCH (4), DUR (60: the samples are 45-60 s, one window each), LR (2e-6), SEED (0), CKPT_FREQ (1000).
# Output: $W/runs/<NAME>_s<SEED>_<jobid>/ (checkpoints/ with the adapter, metrics.train.jsonl, args.yaml); the filled config and the
# filtered sample list in $W/configs/. The adapter then goes through moshi_dialogue.sbatch with LORA=<run>/checkpoints/checkpoint_002000/consolidated.
#SBATCH -J wyi-fd-lora_dialogue
#SBATCH -o lora_dialogue_%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
export HF_HOME="$W/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$W/.cache" TOKENIZERS_PARALLELISM=false
source /etc/profile.d/z00_lmod_pace.sh
module load python/3.11.9
source "$W/envs/moshi-ft/bin/activate"

TRAIN=${TRAIN:?TRAIN=path to train.jsonl}
NAME=${NAME:-lora_dialogue}
PAIRS=${PAIRS:-false}
EVAL=${EVAL:-}
STEPS=${STEPS:-2000}; BATCH=${BATCH:-4}; DUR=${DUR:-60}; LR=${LR:-2e-6}; SEED=${SEED:-0}; CKPT_FREQ=${CKPT_FREQ:-1000}
FW_OUT=${FW_OUT:-1}; FW_PRE=${FW_PRE:-1.0}; FW_POST=${FW_POST:-5.0}
TAG=${TAG:-0}; TAG_W=${TAG_W:-1.0}; TAG_IDS=${TAG_IDS:-}
RES_W=${RES_W:-1.0}; RES_K=${RES_K:-6}
DPO=${DPO:-0}; DPO_BETA=${DPO_BETA:-0.1}; DPO_FRAMES=${DPO_FRAMES:-25}; DPO_W=${DPO_W:-1.0}; SFT_W=${SFT_W:-1.0}; DPO_REF=${DPO_REF:-}; INIT_LORA=${INIT_LORA:-}
DPO_BOOL=false; [ "$DPO" = "1" ] && DPO_BOOL=true
PG=${PG:-0}; PG_W=${PG_W:-1.0}; PG_AUDIO_W=${PG_AUDIO_W:-1.0}; PG_KL=${PG_KL:-0.0}; PG_FRAMES=${PG_FRAMES:-25}
PG_BOOL=false; [ "$PG" = "1" ] && PG_BOOL=true
INIT_LORA_Y=null; [ -n "$INIT_LORA" ] && { [ -f "$INIT_LORA" ] || { echo "INIT_LORA=$INIT_LORA is not a file" >&2; exit 2; }; INIT_LORA_Y="'$INIT_LORA'"; }
TAG_BOOL=false; [ "$TAG" = "1" ] && TAG_BOOL=true
DO_EVAL=false; [ -n "$EVAL" ] && DO_EVAL=true

echo "== node: $(hostname)  job: $SLURM_JOB_ID  $(date)  NAME=$NAME PAIRS=$PAIRS STEPS=$STEPS BATCH=$BATCH DUR=$DUR FW_OUT=$FW_OUT FW_PRE=$FW_PRE FW_POST=$FW_POST TAG=$TAG TAG_W=$TAG_W TAG_IDS=$TAG_IDS RES_W=$RES_W RES_K=$RES_K DPO=$DPO DPO_BETA=$DPO_BETA DPO_FRAMES=$DPO_FRAMES DPO_W=$DPO_W SFT_W=$SFT_W DPO_REF=${DPO_REF:-none} INIT_LORA=${INIT_LORA:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== train: $TRAIN"
if [ "$PAIRS" = "true" ]; then
  case "$TRAIN" in *,*|*:*) echo "PAIRS=true takes one train jsonl, not $TRAIN" >&2; exit 2;; esac
  if ! grep -q "pairs: bool" "$W/moshi-finetune/finetune/data/args.py"; then
    echo "== applying pace/patches/moshi_finetune_pairs.py to $W/moshi-finetune"
    python "$W/pace/patches/moshi_finetune_pairs.py" "$W/moshi-finetune"
  fi
  python -c "import json,sys,collections; rows=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]; by=collections.defaultdict(lambda:{'int':0,'st':0}); [by[r['pair_id']].__setitem__('int' if r['kind']=='int' else 'st', by[r['pair_id']]['int' if r['kind']=='int' else 'st']+1) for r in rows]; print('== pairs:', sum(v['st'] for v in by.values() if v['int']), 'side-talk samples with an interruption partner over', sum(1 for v in by.values() if v['int']), 'scripts')" "$TRAIN"
fi
# the frame-weights patch keeps the stock behaviour at FW_OUT=1, so it is applied once and stays (the config keys need it)
if ! grep -q "frame_weight_outside: float" "$W/moshi-finetune/finetune/data/args.py"; then
  echo "== applying pace/patches/moshi_finetune_frame_weights.py to $W/moshi-finetune"
  python "$W/pace/patches/moshi_finetune_frame_weights.py" "$W/moshi-finetune"
fi
# the decision-tag patch keeps the stock behaviour at tag_frames false, so it is applied once and stays (the config keys need it)
if ! grep -q "tag_frames: bool" "$W/moshi-finetune/finetune/data/args.py"; then
  echo "== applying pace/patches/moshi_finetune_tag_frames.py to $W/moshi-finetune"
  python "$W/pace/patches/moshi_finetune_tag_frames.py" "$W/moshi-finetune"
fi
# the resume-frame patch keeps the stock behaviour at resume_weight 1.0 (it only adds the per-class log), applied once and stays
if ! grep -q "resume_weight: float" "$W/moshi-finetune/finetune/data/args.py"; then
  echo "== applying pace/patches/moshi_finetune_resume_weights.py to $W/moshi-finetune"
  python "$W/pace/patches/moshi_finetune_resume_weights.py" "$W/moshi-finetune"
fi
# the DPO patch keeps the stock behaviour at dpo false (and lora.init_from null), applied once and stays (the config keys need it)
if ! grep -q "_dpo_ref.get(k, \[0.0, 0.0\])" "$W/moshi-finetune/train.py"; then   # the patch is idempotent: this marker is its newest edit (30.5)
  echo "== applying pace/patches/moshi_finetune_dpo.py to $W/moshi-finetune"
  python "$W/pace/patches/moshi_finetune_dpo.py" "$W/moshi-finetune"
fi
if ! grep -q "pg_kl_beta: float" "$W/moshi-finetune/finetune/data/args.py"; then   # the PG patch (design 30.3 / 30.5) on top of the DPO patch; idempotent
  echo "== applying pace/patches/moshi_finetune_pg.py to $W/moshi-finetune"
  python "$W/pace/patches/moshi_finetune_pg.py" "$W/moshi-finetune"
fi
if ! grep -q "ECE 6256 design 41.8: N tag ids" "$W/moshi-finetune/finetune/loss.py"; then   # three tag ids (41.8); idempotent
  echo "== applying pace/patches/moshi_finetune_tag3.py to $W/moshi-finetune"
  python "$W/pace/patches/moshi_finetune_tag3.py" "$W/moshi-finetune"
fi
if ! grep -q "ECE 6256 design 42: own_text" "$W/moshi-finetune/finetune/data/interleaver.py"; then   # design 42.1: the model's own text stream; idempotent
  echo "== applying pace/patches/moshi_finetune_own_text.py to $W/moshi-finetune"
  python "$W/pace/patches/moshi_finetune_own_text.py" "$W/moshi-finetune"
fi
if ! grep -q "ECE 6256 design 42b: frame_w" "$W/moshi-finetune/finetune/data/interleaver.py"; then   # design 42b.1: explicit per-frame weights; idempotent
  echo "== applying pace/patches/moshi_finetune_frame_w.py to $W/moshi-finetune"
  python "$W/pace/patches/moshi_finetune_frame_w.py" "$W/moshi-finetune"
fi
RUN="$W/runs/${NAME}_s${SEED}_${SLURM_JOB_ID}"
CFG="$W/configs/${NAME}_s${SEED}_${SLURM_JOB_ID}.yaml"
# train.py creates the run dir itself and refuses one that already exists, so nothing is written there beforehand.
# The loader opens <sample>.json for every sample; keep only the rows whose alignment json exists (the builder writes one per sample).
# Several sources (<jsonl>[:<weight>], comma-separated) are filtered one by one and handed on with their weights.
TRAIN_USED="$W/configs/${NAME}_s${SEED}_${SLURM_JOB_ID}.train.jsonl"
TRAIN=$(python - "$TRAIN" "$TRAIN_USED" <<'PY'
import json, os, sys
spec, dst = sys.argv[1], sys.argv[2]
out = []
for i, source in enumerate(s for s in spec.split(",") if s.strip()):
    src, _, weight = source.strip().partition(":")
    rows = [json.loads(l) for l in open(src) if l.strip()]
    keep = [r for r in rows if os.path.exists(os.path.splitext(r["path"])[0] + ".json")]
    path = dst if i == 0 else dst.replace(".train.jsonl", f".train{i}.jsonl")
    with open(path, "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    kinds = {}
    for r in keep:
        kinds[r.get("kind", "?")] = kinds.get(r.get("kind", "?"), 0) + 1
    print(f"== source {i}: {len(keep)} of {len(rows)} samples have an alignment json; {sum(r['duration'] for r in keep)/3600:.2f} h; "
          f"kinds {kinds}; weight {weight or '1'}", file=sys.stderr)
    out.append(path + (":" + weight if weight else ""))
print(",".join(out))
PY
)
echo "== train_data: $TRAIN"
if [ "$FW_OUT" != "1" ]; then
  python - "$TRAIN" <<'PY' || { echo "FW_OUT=$FW_OUT needs event times in every sample's json: run synth/scripts/add_event_times.py on the set" >&2; exit 3; }
import json, os, sys
n = m = 0
for src in sys.argv[1].split(","):
    for line in open(src.partition(":")[0]):
        if line.strip():
            n += 1
            m += "event" in json.load(open(os.path.splitext(json.loads(line)["path"])[0] + ".json"))
print(f"== event times in the alignment json: {m} of {n} samples", file=sys.stderr)
sys.exit(0 if m == n and n else 3)
PY
fi
if [ "$TAG" = "1" ]; then
  [ -n "$TAG_IDS" ] || { echo "TAG=1 needs TAG_IDS=<me>,<other>" >&2; exit 3; }
  python - "$TRAIN" <<'PY' || { echo "TAG=1 needs a 'tag' in every sample's json (except in sources whose samples have no event: the no-event samples of design section 26.1, json 'clean'): synth/scripts/add_tag_frames.py writes the tagged copy of the set" >&2; exit 3; }
import json, os, sys
n = m = c = 0
for src in sys.argv[1].split(","):
    for line in open(src.partition(":")[0]):
        if line.strip():
            n += 1
            js = json.load(open(os.path.splitext(json.loads(line)["path"])[0] + ".json"))
            m += "tag" in js
            c += "tag" not in js and "clean" in js and js.get("event") is None
            c += "tag" not in js and js.get("target") == "keep" and "dpo" in js   # design 40.6: keep-talking preferred samples carry no tag (window start in "dpo")
            c += "tag" not in js and "own_text" in js and ("dpo" in js or "frame_w" in js)   # design 42.1 / 42b: on-policy samples carry the model's own tags in "own_text"
print(f"== tag frames in the alignment json: {m} of {n} samples ({c} no-event / keep samples without a tag)", file=sys.stderr)
sys.exit(0 if m + c == n and (m or c) else 3)  # a source of no-event samples alone (28.2 reference pass) is fine
PY
fi
sed "s#__TRAIN__#$TRAIN#g; s#__EVAL__#$EVAL#g; s#__RUN__#$RUN#g; s#__STEPS__#$STEPS#g; s#__BATCH__#$BATCH#g; s#__DUR__#$DUR#g; s#__LR__#$LR#g; s#__SEED__#$SEED#g; s#__CKPT_FREQ__#$CKPT_FREQ#g; s#__DO_EVAL__#$DO_EVAL#g; s#__PAIRS__#$PAIRS#g; s#__FW_OUT__#$FW_OUT#g; s#__FW_PRE__#$FW_PRE#g; s#__FW_POST__#$FW_POST#g; s#__TAG__#$TAG_BOOL#g; s#__TAG_W__#$TAG_W#g; s#__TAG_IDS__#$TAG_IDS#g; s#__RES_W__#$RES_W#g; s#__RES_K__#$RES_K#g; s#__PG__#$PG_BOOL#g; s#__PG_W__#$PG_W#g; s#__PG_AUDIO_W__#$PG_AUDIO_W#g; s#__PG_KL__#$PG_KL#g; s#__PG_FRAMES__#$PG_FRAMES#g; s#__DPO__#$DPO_BOOL#g; s#__DPO_BETA__#$DPO_BETA#g; s#__DPO_FRAMES__#$DPO_FRAMES#g; s#__DPO_W__#$DPO_W#g; s#__SFT_W__#$SFT_W#g; s#__DPO_REF__#$DPO_REF#g; s#__INIT_LORA__#$INIT_LORA_Y#g" \
    "$W/pace/configs/lora_dialogue.template.yaml" > "$CFG"
[ "${NO_CKPT:-0}" = "1" ] && sed -i 's/^do_ckpt: true/do_ckpt: false/' "$CFG"   # smoke tests (design 42.1): no adapter written
echo "== config: $CFG"; cat "$CFG"

cd "$W/moshi-finetune"
for i in 1 2 3 4 5 6; do                       # a GPU just released by another job can report "busy or unavailable" for a while
  python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null && break
  echo "== CUDA not ready on $(hostname) (try $i), waiting 20 s"; sleep 20
  [ $i -eq 6 ] && { echo "== CUDA unavailable on this node; giving up (resubmit elsewhere)"; exit 3; }
done
echo "== moshi-finetune @ $(git rev-parse --short HEAD) $(git status --short finetune/data | tr '\n' ' ')"
START=$(date +%s)
torchrun --nproc-per-node 1 --master_port $((20000 + RANDOM % 20000)) -m train "$CFG"
echo "== train wall time: $(( $(date +%s) - START )) s"
[ -f "$RUN/metrics.train.jsonl" ] && tail -2 "$RUN/metrics.train.jsonl" | cut -c1-300 || echo "== no metrics file (the DPO reference pass writes only dpo_ref.json)"
du -sh "$RUN"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo LORA_DONE
