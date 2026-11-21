#!/bin/bash
# P11 judge: DeepSeek and MiMo, one pass each, five event arms, all four seed-1 runs
cd ~/scratch/ece6256; source envs/moshi-ft/bin/activate
A="st_unrelated st_related int st_unrelated+r_far st_related+r_far"
for v in listen listen_tag; do for s in dlg_v1 dlg_v1_libri; do
  R=runs/moshi_${s}_default_tag_lora_${v}_s1; O=results_p11/labels/${s}_${v}_s1; mkdir -p $O
  for j in deepseek mimo; do
    python -I pace/scripts/dialogue_judge.py --run_root $R/raw --arms $A --judge $j --passes 1 --out_dir $O > $O/judge_$j.log 2>&1 &
  done; wait
  echo "$(date +%H:%M) $s $v: $(tail -qn1 $O/judge_*.log | tr '\n' ' ')"
done; done
echo JUDGE_ALL_DONE
