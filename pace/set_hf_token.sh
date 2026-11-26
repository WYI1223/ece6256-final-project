#!/usr/bin/env bash
# Store the owner's Hugging Face access token for gated downloads (design 41.1: kyutai/moshika-rl-seamless, whose terms the owner
# accepted on the Hub) in ~/scratch/ece6256/hf/token, the token file the huggingface_hub library reads when HF_HOME is
# ~/scratch/ece6256/hf (every job sets that). Interactive: typed on ICE, never echoed, never in the shell history, never in git.
# From any laptop shell:
#
#   ssh -t pace bash scratch/ece6256/pace/set_hf_token.sh
#
# Afterwards the token is checked against https://huggingface.co/api/whoami-v2 without being printed (HTTP 200 = works, 401 = rejected).
set -euo pipefail
umask 077
hf="$HOME/scratch/ece6256/hf"
mkdir -p "$hf"

printf 'Paste the Hugging Face access token (starts with hf_; the input is hidden), then press Enter: '
IFS= read -rs k
echo
k=${k//[$'\r\n\t ']/}
if [[ ! $k =~ ^hf_[A-Za-z0-9]{20,}$ ]]; then
  echo "got ${#k} characters, which does not look like a Hugging Face token (hf_...); nothing written" >&2
  exit 1
fi
printf '%s' "$k" > "$hf/token"
chmod 600 "$hf/token"
echo "saved: $hf/token (${#k} characters, ${k:0:3}...)"

code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -H "Authorization: Bearer $k" https://huggingface.co/api/whoami-v2 || echo 000)
case $code in
  200) echo "token check: HTTP 200, the token works" ;;
  401) echo "token check: HTTP 401, the Hub rejects this token (typo or revoked); run this again" >&2; exit 1 ;;
  000) echo "token check skipped: no network from this node; the token is saved anyway" ;;
  *)   echo "token check: HTTP $code (unexpected); the token is saved anyway" ;;
esac
