#!/bin/bash
# Self-packing of a run's own raw/ products (coordinator, 11/25, file-count quota): tar raw/ uncompressed next to it (raw.tar), check that
# the tar lists exactly the files of the directory, then remove the loose files under raw/. Everything else in the run dir
# (checks.md, clip_checks.csv, clips_*.csv, logs) stays. usage: bash pack_raw.sh <run dir> [keep]   ("keep" = tar + verify only, no removal)
R=$1; MODE=${2:-remove}
[ -d "$R/raw" ] || { echo "no $R/raw"; exit 1; }
cd "$R" || exit 1
N=$(find raw -type f | wc -l)
if [ -s raw.tar ]; then echo "raw.tar exists"; else tar cf raw.tar raw || { echo "tar failed"; rm -f raw.tar; exit 1; }; fi
T=$(tar tf raw.tar | grep -vc '/$') || { echo "tar not listable"; exit 1; }
MISSING=$(comm -23 <(find raw -type f | sort) <(tar tf raw.tar | grep -v '/$' | sort) | wc -l)
echo "$R: $N files in raw/, $T entries in raw.tar, $MISSING files not in the tar, $(du -h raw.tar | cut -f1), md5 $(md5sum raw.tar | cut -d' ' -f1)"
[ "$N" -eq "$T" ] && [ "$MISSING" -eq 0 ] || { echo "VERIFY FAILED: raw/ left untouched"; exit 2; }
if [ "$MODE" = remove ]; then
  find raw -type f -delete && find raw -type d -empty -delete
  echo "loose files removed; left: $(find raw -type f 2>/dev/null | wc -l) files under raw/ ($(ls -d raw 2>/dev/null || echo 'raw/ gone'))"
fi
