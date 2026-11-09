#!/usr/bin/env bash
# Network-only downloads (weights and data); run on a login node after setup_env.sh:
#   nohup bash ~/scratch/ece6256/pace/download_assets.sh > ~/scratch/ece6256/logs/download_assets.log 2>&1 &
# 1) kyutai/moshiko-pytorch-bf16 (public, CC-BY 4.0, ~16 GB) into $HF_HOME so the GPU job finds it in cache.
# 2) 8 stereo dialogues from kyutai/DailyTalkContiguous (the format moshi-finetune expects: left = Moshi,
#    right = user, plus a timestamped transcript .json per file) -> $W/data/dailytalk_smoke/smoke.jsonl
# 3-5) side-talk synthesis: Behavior-SD validation+test (3.2 GB), LibriSpeech dev-clean, Chatterbox weights.
# FDB v1.5 itself comes from the Google Drive folder in pilot_R/README_pilot.md -> $W/data/fdb_v1_5/v1_5.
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

echo "== side-talk synthesis assets (synth/README.md) =="
# 3) Behavior-SD validation + test splits (yhytoto12/behavior-sd, CC BY 4.0; 2 x ~1.6 GB as webdataset tars),
#    extracted to $W/data/behavior_sd/extracted/<split>/<id>.{flac,json}; the tars are deleted afterwards (quota).
python - <<'PY'
import os
from huggingface_hub import snapshot_download
W = os.path.expanduser(os.environ.get("W", "~/scratch/ece6256"))
p = snapshot_download("yhytoto12/behavior-sd", repo_type="dataset", allow_patterns=["README.md", "validation/*", "test/*"],
                      local_dir=f"{W}/data/behavior_sd/raw")
print("behavior-sd raw at", p)
PY
for split in validation test; do
  mkdir -p "$W/data/behavior_sd/extracted/$split"
  for t in "$W/data/behavior_sd/raw/$split"/*.tar; do
    [ -f "$t" ] && tar -xf "$t" -C "$W/data/behavior_sd/extracted/$split" && echo "extracted $(basename "$t")"
  done
  ls -l "$W/data/behavior_sd/raw/$split"/ >> "$W/data/behavior_sd/raw_tar_listing.txt" 2>/dev/null || true
  rm -f "$W/data/behavior_sd/raw/$split"/*.tar
  echo "$split: $(ls "$W/data/behavior_sd/extracted/$split"/*.flac | wc -l) dialogues"
done
# 4) LibriSpeech dev-clean (CC BY 4.0, 337 MB): different-speaker background speech for the control arm
mkdir -p "$W/data/librispeech"
if [ ! -d "$W/data/librispeech/LibriSpeech/dev-clean" ]; then
  curl -sfL https://www.openslr.org/resources/12/dev-clean.tar.gz -o "$W/data/librispeech/dev-clean.tar.gz"
  tar -xzf "$W/data/librispeech/dev-clean.tar.gz" -C "$W/data/librispeech" && rm -f "$W/data/librispeech/dev-clean.tar.gz"
fi
echo "librispeech dev-clean: $(find "$W/data/librispeech/LibriSpeech/dev-clean" -name '*.flac' | wc -l) files"
# 5) Chatterbox weights: only the five files ChatterboxTTS.from_pretrained loads (3.2 GB; the whole repo is 13.9 GB)
python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("ResembleAI/chatterbox", allow_patterns=["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt"])
print("chatterbox weights at", p)
PY

echo ASSETS_DONE
