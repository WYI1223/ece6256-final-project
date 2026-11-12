#!/bin/bash
# xfer_ice.sh [items.txt]
# Pull directories of ~/scratch/ece6256 on ICE to a local archive as one tar per directory (Git Bash on Windows works).
# Each line of items.txt is "<reldir>" or "<reldir>|<glob for find -not -path>"; without a file the 2026-11-12 list is used.
# The sender side is scripts/stream_tar.sh (regular files only, symlinks skipped; it reports md5 and file count on stderr);
# every archive is verified against that md5 and count on arrival and marked with <name>.tar.ok, so a rerun skips it.
#   DEST=/d/ece6256_ice HOST=pace bash pace/scripts/xfer_ice.sh my_items.txt
DEST=${DEST:-/f/Learn/ece6256finalproject/ice}
HOST=${HOST:-pace}
REMOTE_W=${REMOTE_W:-scratch/ece6256}
mkdir -p "$DEST"
LOG="$DEST/transfer.log"
if [ -n "$1" ]; then ITEMS=$(grep -v '^#' "$1"); else ITEMS="
runs/moshi_synth_val_v0
runs/moshi_fdb_full
runs/moshi_fdb_pad2
runs/moshi_fdb_g0
runs/moshi_fdb_g0_pad2
runs/g0
runs/lora_both_v0_s0_6912039|*/checkpoint_001000/*
runs/lora_lexical_only_v0_s0_6912041|*/checkpoint_001000/*
runs/lora_acoustic_only_v0_s0_6910212|*/checkpoint_001000/*
runs/moshi_synth_test_v0
runs/moshi_synth_test_lora_both_v0
runs/moshi_synth_test_lora_lexical_only_v0
runs/moshi_synth_test_lora_acoustic_only_v0
data/synth/fdb_test_v0
data/synth/fdb_val_v0
data/synth/tts_val_v0
data/synth/tts_test_v0
"; fi
echo "=== start $(date '+%F %T')" | tee -a "$LOG"
bad=0
for spec in $ITEMS; do
  it="${spec%%|*}"; ex=""; [ "$spec" != "$it" ] && ex="${spec#*|}"
  tag=$(echo "$it" | tr '/' '_')
  out="$DEST/$tag.tar"; err="$DEST/$tag.err"
  if [ -f "$out.ok" ]; then echo "skip $it (already verified)" | tee -a "$LOG"; continue; fi
  t0=$(date +%s)
  ssh "$HOST" "bash $REMOTE_W/pace/scripts/stream_tar.sh '$it' '$ex'" > "$out" 2> "$err"
  rc=$?
  t1=$(date +%s)
  remote=$(grep -o 'MD5 [0-9a-f]* FILES [0-9]* RC [0-9]*' "$err" | tail -1)
  rmd5=$(echo "$remote" | awk '{print $2}'); rn=$(echo "$remote" | awk '{print $4}')
  lmd5=$(md5sum "$out" | cut -d' ' -f1)
  ln=$(tar tf "$out" 2>/dev/null | wc -l)
  size=$(stat -c %s "$out")
  status=BAD
  if [ "$rc" -eq 0 ] && [ -n "$rmd5" ] && [ "$lmd5" = "$rmd5" ] && [ "$ln" = "$rn" ]; then status=OK; echo "$lmd5 $ln" > "$out.ok"; rm -f "$err"; else bad=$((bad+1)); fi
  printf "%s %s files=%s/%s MB=%d secs=%s MB/s=%d md5=%s\n" "$status" "$it" "$ln" "$rn" "$((size/1048576))" "$((t1-t0))" "$((size/1048576/(t1-t0+1)))" "$lmd5" | tee -a "$LOG"
done
echo "=== end $(date '+%F %T') bad=$bad" | tee -a "$LOG"
exit $bad
