#!/bin/bash
# One-time, login node with network (design/dialogue_test.md 38.5): the MiniCPM-o 4.5 weights and a small overlay env.
#   1. weights: openbmb/MiniCPM-o-4_5 at revision fb09628e (Apache-2.0, not gated) into the project's HF cache ($W/hf), only what
#      inference needs: the four safetensors + index, configs, tokenizer files, the remote code (*.py), assets/token2wav/ (the vocoder)
#      and assets/HT_ref_audio.wav (the model card's duplex reference voice); the demo mp4 / png / other wavs are left out (about 20 GB).
#   2. env $W/envs/minicpmo: a venv of the same Python (3.11.9) whose .pth reads $W/envs/moshi-ft's site-packages (torch 2.6.0,
#      torchaudio 2.6.0, numpy, scipy, soundfile, huggingface_hub, ...) read-only; only what the model card adds is installed into the
#      overlay, every package pinned and --no-deps, so pip never touches moshi-ft: transformers 4.51.0 (+ tokenizers), accelerate,
#      minicpmo-utils 1.0.6 (stepaudio2 / s3tokenizer: the token2wav vocoder) and the vocoder's missing dependencies (onnxruntime, onnx,
#      librosa and its small dependencies). No pip cache (PIP_NO_CACHE_DIR=1), no .pyc (--no-compile, PYTHONDONTWRITEBYTECODE=1), no pip
#      of its own (moshi-ft's pip runs inside the overlay). decord / moviepy (video only) and scikit-learn are not installed.
#      Coordinator's rule (11/27): at most 25,000 files; check `lfs quota` first (after the install <= 975k files and <= 285 GB).
#   STEP=weights | env | check | all (default all). Logs: $W/logs/setup_minicpmo_<step>.log when run through nohup.
set -eo pipefail
W=${W:-$HOME/scratch/ece6256}
REV=fb09628e98b1f55d8d5b863e0eccfcdd11bff499
E=$W/envs/minicpmo
BASE=$W/envs/moshi-ft
STEP=${STEP:-all}
if ! command -v module >/dev/null 2>&1; then
  for f in /etc/profile.d/z00_lmod_pace.sh /etc/profile.d/modules.sh; do [ -r "$f" ] && source "$f" && break; done
fi
module load python/3.11.9
quota() { lfs quota -u "$USER" /storage/ice1 | tail -1 | awk '{printf "%.1f GB, %s files", $2 / 1048576, $6}'; }
echo "== $(date) STEP=$STEP quota used: $(quota)"

if [ "$STEP" = "weights" ] || [ "$STEP" = "all" ]; then
  echo "== 1. weights openbmb/MiniCPM-o-4_5@$REV -> $W/hf"
  S=$(date +%s)
  HF_HOME="$W/hf" HF_HUB_ENABLE_HF_TRANSFER=0 "$BASE/bin/python" -I -c "
from huggingface_hub import snapshot_download
p = snapshot_download('openbmb/MiniCPM-o-4_5', revision='$REV', max_workers=8,
                      allow_patterns=['*.json', '*.py', 'merges.txt', 'vocab.json', '*.safetensors', 'assets/token2wav/*', 'assets/HT_ref_audio.wav'])
print('snapshot', p)
"
  echo "== weights wall $(( $(date +%s) - S )) s; $(du -shL "$W/hf/hub/models--openbmb--MiniCPM-o-4_5/snapshots/$REV" | cut -f1); quota used: $(quota)"
fi

export PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1        # ICE file-count quota: no pip cache, no .pyc
if [ "$STEP" = "env" ] || [ "$STEP" = "all" ]; then
  echo "== 2. overlay env $E on $BASE"
  # `venv --system-site-packages` would expose the module Python's site-packages, not moshi-ft's (moshi-ft is itself a venv), so the
  # overlay reads moshi-ft through a .pth line instead; --without-pip: pip itself also comes from moshi-ft (saves ~1,000 files)
  [ -x "$E/bin/python" ] || python -m venv --without-pip "$E"
  SP=$("$E/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  BSP=$("$BASE/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  mkdir -p "$SP"
  echo "$BSP" > "$SP/_moshi_ft_base.pth"                  # appended after the overlay's own site-packages: the overlay wins
  "$E/bin/python" -c "import sys, pip; assert sys.prefix == '$E', sys.prefix; print('pip', pip.__version__, 'from', pip.__file__, 'installing into', sys.prefix)"
  "$E/bin/python" -m pip install --no-cache-dir --no-compile --no-deps --disable-pip-version-check \
    "transformers==4.51.0" "tokenizers==0.21.1" "accelerate==1.6.0" "psutil==7.0.0" \
    "minicpmo-utils==1.0.6" \
    "onnxruntime==1.21.0" "coloredlogs==15.0.1" "humanfriendly==10.0" "flatbuffers==25.2.10" "onnx==1.17.0" \
    "librosa==0.10.2.post1" "audioread==3.0.1" "lazy_loader==0.4" "msgpack==1.1.0" "pooch==1.8.2" "platformdirs==4.3.7" \
    "soxr==0.5.0.post1" "decorator==5.2.1"
  # scikit-learn (librosa's dependency for decompose / segment, ~1,500 files) is left out: the vocoder only needs librosa.filters.mel
  echo "== env size $(du -sh "$E" | cut -f1), files $(find "$E" -type f | wc -l); quota used: $(quota)"
fi

if [ "$STEP" = "sage" ]; then                         # design 38.6: the fourteenth system, same env; only after MiniCPM-o's weights are gone
  SREV=d1a9ca4b0a478203ebce882db61279fa9aecd878         # internlm/Sage-Interaction (complete: all 1,414 tensors incl. TTS, its own token2wav)
  DREV=d3bc2703e0e7f4ec357fc3c73153dd9e9332f9d3         # InternLM/Sage-Interaction on GitHub: the demo's model-side helpers and prompt
  echo "== sage 1. weights internlm/Sage-Interaction@$SREV -> $W/hf"
  S=$(date +%s)
  HF_HOME="$W/hf" "$BASE/bin/python" -I -B -c "
from huggingface_hub import snapshot_download
p = snapshot_download('internlm/Sage-Interaction', revision='$SREV', max_workers=8,
                      allow_patterns=['*.json', '*.py', 'merges.txt', 'vocab.json', '*.safetensors', 'assets/token2wav/*'])
print('snapshot', p)
"
  echo "== weights wall $(( $(date +%s) - S )) s; $(du -shL "$W/hf/hub/models--internlm--Sage-Interaction/snapshots/$SREV" | cut -f1); quota used: $(quota)"
  T=$W/third_party/sage_interaction_$DREV/demo/sage_demo
  mkdir -p "$T/prompts"
  for f in streaming_actions.py prompts/frontend.txt; do
    curl -sSL --fail -m 60 "https://raw.githubusercontent.com/InternLM/Sage-Interaction/$DREV/demo/sage_demo/$f" -o "$T/$f"
  done
  echo "== demo files: $(md5sum "$T/streaming_actions.py" "$T/prompts/frontend.txt" | tr '\n' ' ')"
fi

if [ "$STEP" = "check" ] || [ "$STEP" = "env" ] || [ "$STEP" = "all" ]; then
  echo "== 3. import check (CPU)"
  "$E/bin/python" -I -c "
import torch, torchaudio, transformers, tokenizers, accelerate, numpy, scipy, soundfile, onnxruntime, onnx, librosa, s3tokenizer, stepaudio2, huggingface_hub
print('torch', torch.__version__, torch.__file__)
print('transformers', transformers.__version__, transformers.__file__)
print('numpy', numpy.__version__, 'librosa', librosa.__version__, 'onnxruntime', onnxruntime.__version__, 'hub', huggingface_hub.__version__)
from librosa.filters import mel; print('mel ok', mel(sr=24000, n_fft=1920, n_mels=80).shape)
from stepaudio2 import Token2wav; print('Token2wav ok')
"
fi
echo "== done $(date); quota used: $(quota)"
