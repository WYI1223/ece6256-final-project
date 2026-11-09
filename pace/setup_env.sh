#!/usr/bin/env bash
# One-time environment setup on PACE-ICE: the moshi-finetune venv (training, Moshi inference, G0 gate,
# metrics) and a second venv for Chatterbox (side-talk synthesis). Everything goes to scratch
# (home is 30 GB and nearly full). Run on a login node, e.g.:
#   nohup bash ~/scratch/ece6256/pace/setup_env.sh > ~/scratch/ece6256/logs/setup_env.log 2>&1 &
# Takes about 15 minutes (two torch 2.6 installs are most of it). Idempotent: re-running skips what exists.
set -euo pipefail
W=${W:-$HOME/scratch/ece6256}
mkdir -p "$W"/{envs,hf,pipcache,data,runs,logs,configs}
export HF_HOME="$W/hf" PIP_CACHE_DIR="$W/pipcache" XDG_CACHE_HOME="$W/.cache"

# `module` is a shell function; make it available in a non-login shell too.
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
    [ -r "$f" ] && source "$f" && break
  done
fi
module load python/3.11.9
python --version

if [ ! -x "$W/envs/moshi-ft/bin/python" ]; then
  python -m venv "$W/envs/moshi-ft"
fi
source "$W/envs/moshi-ft/bin/activate"
python -m pip install -q -U pip wheel setuptools

if [ ! -d "$W/moshi-finetune/.git" ]; then
  git clone https://github.com/kyutai-labs/moshi-finetune.git "$W/moshi-finetune"
fi
cd "$W/moshi-finetune"
git rev-parse HEAD | tee "$W/logs/moshi-finetune.commit"

# Upstream's last commit (2025-07) pins sphn==0.1.12, which conflicts with the current moshi package
# (needs sphn>=0.2) -> pip ResolutionImpossible. Apply the open upstream PR #22 (sphn pin +
# CUDA_VISIBLE_DEVICES fallback) unless it is already in.
PATCH="$(cd "$(dirname "$0")" && pwd)/patches/pr22-sphn-cuda-visible-devices.diff"
if git apply --check "$PATCH" 2>/dev/null; then
  git apply "$PATCH" && echo "applied $(basename "$PATCH")"
else
  echo "patch already applied (or upstream fixed it)"
fi

# torch==2.6 (CUDA 12.4 build from PyPI), moshi from git, sphn, whisper_timestamped, ...
pip install -e .
# Keep torchaudio matched to torch (pip otherwise picks 2.11), and add what the G0 identity gate needs
# (scripts/g0_gate_fdb.py: speechbrain ECAPA, pandas, soundfile) without touching the pinned core.
printf 'torch==2.6.0
torchaudio==2.6.0
numpy==2.2.6
moshi==0.2.13
sphn==0.2.1
' > "$W/configs/constraints_moshi_ft.txt"
pip install -c "$W/configs/constraints_moshi_ft.txt" "torchaudio==2.6.0" "speechbrain==1.0.3" pandas soundfile

python - <<'PY'
import torch, torchaudio, sphn, moshi, speechbrain
print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| torchaudio", torchaudio.__version__, "| speechbrain", speechbrain.__version__)
print("sphn", sphn.__version__ if hasattr(sphn, "__version__") else "ok")
print("moshi", getattr(moshi, "__version__", "ok"))
PY
pip freeze > "$W/logs/pip_freeze_$(date +%Y%m%d).txt"
pip install -q -c "$W/configs/constraints_moshi_ft.txt" openai python-dotenv   # FDB's GPT-4o judge (scripts/fdb_behavior_labels.py)
deactivate

# --- second venv: Chatterbox voice cloning for the side-talk synthesis pipeline (synth/scripts/tts_events.py).
# chatterbox-tts 0.1.7 pins numpy<2, transformers==5.2.0, torch==2.6.0 (PyPI build = CUDA 12.4), gradio 6.8:
# it cannot live in moshi-ft (numpy 2.2, huggingface_hub<1.0). setuptools<81 because perth imports pkg_resources.
if [ ! -x "$W/envs/chatterbox/bin/python" ]; then
  python -m venv "$W/envs/chatterbox"
fi
source "$W/envs/chatterbox/bin/activate"
python -m pip install -q --upgrade "pip<25.3" "setuptools<81" wheel
pip install "chatterbox-tts==0.1.7" "setuptools<81" soundfile scipy
python - <<'PY'
import torch, torchaudio, numpy, transformers, chatterbox
print("chatterbox env: torch", torch.__version__, "torchaudio", torchaudio.__version__, "numpy", numpy.__version__, "transformers", transformers.__version__)
PY
pip freeze > "$W/logs/pip_freeze_chatterbox_$(date +%Y%m%d).txt"
rm -rf "$W/pipcache"/*   # 3 GB of wheels; the scratch quota is 300 GB for the whole account
echo SETUP_DONE
