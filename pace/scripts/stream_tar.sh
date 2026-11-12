#!/bin/bash
# stream_tar.sh <reldir> [exclude-path-glob]
# tar of the regular files under <reldir> (relative to ~/scratch/ece6256; symlinks skipped) to stdout;
# "MD5 <hash> FILES <n> RC <rc>" to stderr so the receiver (scripts/xfer_ice.sh) can verify the archive.
set -o pipefail
cd ~/scratch/ece6256 || exit 1
d="$1"; ex="${2:-}"
[ -d "$d" ] || { echo "no such dir: $d" >&2; exit 2; }
if [ -n "$ex" ]; then n=$(find "$d" -type f -not -path "$ex" | wc -l); else n=$(find "$d" -type f | wc -l); fi
tmp=$(mktemp)
if [ -n "$ex" ]; then
  find "$d" -type f -not -path "$ex" -print0 | tar --null -T - -cf - | tee >(md5sum | cut -d' ' -f1 > "$tmp")
else
  find "$d" -type f -print0 | tar --null -T - -cf - | tee >(md5sum | cut -d' ' -f1 > "$tmp")
fi
rc=$?
for i in $(seq 1 200); do [ -s "$tmp" ] && break; sleep 0.1; done
echo "MD5 $(cat "$tmp") FILES $n RC $rc" >&2
rm -f "$tmp"
exit $rc
