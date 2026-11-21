#!/bin/bash
# judge one run: DeepSeek and MiMo, one pass each, five event arms.  judge.sh RUN_DIR OUT_DIR
cd ~/scratch/ece6256; source envs/moshi-ft/bin/activate
A="st_unrelated st_related int st_unrelated+r_far st_related+r_far"
mkdir -p $2
for j in deepseek mimo; do
  python -I pace/scripts/dialogue_judge.py --run_root $1/raw --arms $A --judge $j --passes 1 --out_dir $2 > $2/judge_$j.log 2>&1 &
done; wait
for j in deepseek mimo; do  # refill any failed calls once
  python -I pace/scripts/dialogue_judge.py --run_root $1/raw --arms $A --judge $j --passes 1 --out_dir $2 >> $2/judge_$j.log 2>&1 &
done; wait
echo "JUDGE_DONE $(tail -qn1 $2/judge_*.log | tr '\n' ' ')"
