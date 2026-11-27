#!/usr/bin/env python3
"""Smoke set for the HumDial-FDBench pipeline (design 40.3 limits: no dev set, so the pipeline is smoke-tested on our own clips):
two FDB v1.5 talking_to_other clips (already seen data) laid out like humdial_extract_en.py writes the sealed test, under each of
the four subset names, with segment files built from FDB's overlap timestamps [t0, t1]: [0, t0], [t0, t1], [t1, t1 + 1].
Nothing from the HumDial test pack is used. Usage: python -I -B humdial_smoke_set.py --fdb $W/data/fdb_v1_5/v1_5 --out $W/data/humdial_smoke
"""
import argparse
import json
import shutil
from pathlib import Path

import soundfile as sf

SUBSETS = ["talk_to_others", "others_talk_to_user_after", "others_talk_to_user_before", "ask"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for sub in SUBSETS:
        meta = {}
        for k, src_id in enumerate(["1", "2"], 1):
            src = Path(a.fdb) / "talking_to_other" / src_id
            cid = f"9000_000{k}"
            d = Path(a.out) / sub / cid
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "input.wav", d / "input.wav")
            if sub != "others_talk_to_user_before":
                shutil.copy2(src / "clean_input.wav", d / "clean_input.wav")
            t0, t1 = json.loads((src / "metadata.json").read_text(encoding="utf-8"))["timestamps"]
            dur = sf.info(str(src / "input.wav")).duration
            segs = [{"xmin": 0.0, "xmax": t0, "text": ""}, {"xmin": t0, "xmax": t1, "text": ""}, {"xmin": t1, "xmax": min(dur, t1 + 1), "text": ""}]
            meta[cid] = {"sentence": {"final_duration": dur, "speech_segments": segs}}
        (Path(a.out) / sub / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print("smoke set written")


if __name__ == "__main__":
    main()
