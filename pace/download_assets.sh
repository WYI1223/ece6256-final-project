#!/usr/bin/env bash
# Network-only downloads for the LoRA smoke test; run on a login node after setup_env.sh:
#   nohup bash ~/scratch/ece6256/pace/download_assets.sh > ~/scratch/ece6256/logs/download_assets.log 2>&1 &
# 1) kyutai/moshiko-pytorch-bf16 (public, CC-BY 4.0, ~16 GB) into $HF_HOME so the GPU job finds it in cache.
# 2) 8 stereo dialogues from kyutai/DailyTalkContiguous (the format moshi-finetune expects: left = Moshi,
#    right = user, plus a timestamped transcript .json per file) -> $W/data/dailytalk_smoke/smoke.jsonl
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
export HF_HOME="$W/hf"
source "$W/envs/moshi-ft/bin/activate"

echo "== weights =="
python - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download("kyutai/moshiko-pytorch-bf16")
total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)
print("snapshot:", p, f"{total/1e9:.1f} GB")
PY

echo "== sample data =="
D="$W/data/dailytalk_smoke"
mkdir -p "$D/data_stereo"
BASE=https://huggingface.co/datasets/kyutai/DailyTalkContiguous/resolve/main
[ -f "$D/dailytalk_full.jsonl" ] || curl -sfL "$BASE/dailytalk.jsonl" -o "$D/dailytalk_full.jsonl"
for i in 0 1 10 100 1000 1001 1002 1003; do
  for ext in wav json; do
    [ -s "$D/data_stereo/$i.$ext" ] || curl -sfL "$BASE/data_stereo/$i.$ext" -o "$D/data_stereo/$i.$ext"
  done
done
python - "$D" <<'PY'
import json, sys
from pathlib import Path
import sphn
d = Path(sys.argv[1])
wavs = sorted(str(p) for p in (d / "data_stereo").glob("*.wav"))
durs = sphn.durations(wavs)
with open(d / "smoke.jsonl", "w") as f:
    for p, dur in zip(wavs, durs):
        if dur is None:
            continue
        f.write(json.dumps({"path": p, "duration": dur}) + "\n")
        print(f"{Path(p).name:10s} {dur:6.1f} s  transcript={'yes' if Path(p).with_suffix('.json').exists() else 'NO'}")
print("wrote", d / "smoke.jsonl")
PY
# ECAPA-TDNN speaker encoder for the G0 identity gate (scripts/g0_gate_fdb.py), ~85 MB, into the same HF cache
python - <<'PY'
from huggingface_hub import snapshot_download
print("ecapa at", snapshot_download("speechbrain/spkrec-ecapa-voxceleb"))
PY

echo ASSETS_DONE
