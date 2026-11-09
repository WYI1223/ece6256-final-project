#!/usr/bin/env bash
# Store an OpenAI API key for fdb_behavior_labels.py / synth gen_events_text.py in
# ~/scratch/ece6256/configs/openai.env (mode 600). Interactive: the key is typed on ICE,
# never echoed, never in the shell history, never in git. From any laptop shell
# (PowerShell too, there are no quotes for it to strip):
#
#   ssh -t pace bash scratch/ece6256/pace/set_openai_key.sh
#
# Afterwards the key is checked against https://api.openai.com/v1/models without being printed
# (HTTP 200 = works, 401 = OpenAI rejects it).
set -euo pipefail
umask 077
cfg="$HOME/scratch/ece6256/configs"
mkdir -p "$cfg"

printf 'Paste the OpenAI API key (starts with sk-; the input is hidden), then press Enter: '
IFS= read -rs k
echo
k=${k//[$'\r\n\t ']/}          # strip CR/LF/tabs/spaces that a paste may add
if [[ ! $k =~ ^sk-[A-Za-z0-9_-]{20,}$ ]]; then
  echo "got ${#k} characters, which does not look like an OpenAI key (sk-...); nothing written" >&2
  exit 1
fi
printf 'OPENAI_API_KEY=%s\n' "$k" > "$cfg/openai.env"
chmod 600 "$cfg/openai.env"
echo "saved: $cfg/openai.env (${#k} characters, ${k:0:3}...)"

code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 \
       -H "Authorization: Bearer $k" https://api.openai.com/v1/models || echo 000)
case $code in
  200) echo "key check: HTTP 200, the key works" ;;
  401) echo "key check: HTTP 401, OpenAI rejects this key (typo or revoked); run this again" >&2; exit 1 ;;
  000) echo "key check skipped: no network from this node; the key is saved anyway" ;;
  *)   echo "key check: HTTP $code (unexpected); the key is saved anyway" ;;
esac
