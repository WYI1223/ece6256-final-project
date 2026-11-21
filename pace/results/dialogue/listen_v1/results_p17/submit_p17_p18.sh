#!/bin/bash
# P17: lora_dlg_orig169 seed 1 (original-timing control on the 169 scripts; owner's s0 = 7205155, design 24.1).
# P18: lora_dlg_listen_tag_n400 seed 1 (middle point of the data-size curve; owner's s0 = 7209627, design 23).
# Same settings as the owners' seed-0 runs; each followed by the six-arm dlg_v1 evaluation (afterok).
set -euo pipefail
W=$HOME/scratch/ece6256; cd "$W/logs"; D=$W/data/synth
EV="SET=dlg_v1 SCRIPTS=$W/synth/events/dialogue_v1.jsonl SKIP_TTS=1 SKIP_RENDER=1 TAR=0 CONDS=default TAG_IDS=1019,850"
go() {  # name tag-or-empty data-dir
  local name=$1 extra=$2 data=$3
  t=$(env PAIRS=false FW_OUT=0.1 TRAIN="$data/train_int.jsonl:1,$data/train_st.jsonl:1" $extra NAME=$name SEED=1 CKPT_FREQ=2000 \
      sbatch --parsable $W/pace/slurm/lora_dialogue.sbatch)
  e=$(env $EV REPLY_ARMS="st_unrelated+r_far st_related+r_far" LORA=$W/runs/${name}_s1_${t}/checkpoints/checkpoint_002000/consolidated LORA_TAG=${name#lora_dlg_}_s1 \
      sbatch --parsable -t 02:30:00 --dependency=afterok:$t --kill-on-invalid-dep=yes $W/pace/slurm/moshi_dialogue.sbatch)
  echo "$name: train $t  eval $e"
}
go lora_dlg_orig169 "" $D/train_dlg_v1_orig169
go lora_dlg_listen_tag_n400 "TAG=1 TAG_W=5 TAG_IDS=1019,850" $D/train_v2_n400
