#!/usr/bin/env python3
"""Copy the event times of a step-2 training set into the alignment json moshi-finetune reads (frame-weighted loss,
pace/patches/moshi_finetune_frame_weights.py). build_dialogue_train.py writes, per sample, <id>.json ({"alignments": ...}, the
file the trainer opens) and <id>.ref.json (what went in, with "event_start" / "event_end" and, in the reply cells, "reply_start" /
"reply_end", seconds from the file's start). This adds to every <id>.json an "event" object {"start", "end", "reply_start",
"reply_end"}; the builder now writes it itself for new sets, so this is for sets built before (train_dlg_v1). Idempotent; the
alignments are left untouched.

  python -I synth/scripts/add_event_times.py ~/scratch/ece6256/data/synth/train_dlg_v1/data_stereo
"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
refs = sorted(d.glob("*.ref.json"))
done = already = missing = no_event = 0
for ref_path in refs:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    j = ref_path.with_name(ref_path.name[: -len(".ref.json")] + ".json")
    if not j.exists():
        missing += 1
        continue
    if ref.get("event_start") is None:
        no_event += 1
        continue
    event = {"start": ref["event_start"], "end": ref.get("event_end"), "reply_start": ref.get("reply_start"), "reply_end": ref.get("reply_end")}
    data = json.loads(j.read_text(encoding="utf-8"))
    if data.get("event") == event:
        already += 1
        continue
    data["event"] = event
    j.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    done += 1
print(f"{len(refs)} ref files: event written to {done} json, {already} already had it, {missing} without a json, {no_event} without an event time")
sys.exit(1 if missing or no_event else 0)
