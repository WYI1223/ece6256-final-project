#!/usr/bin/env python3
"""Design 41.13: the free-talk probe input. Every sample of a tree probe set (build_tree_samples.py probe: <work>/data_stereo/<tree>_<leaf>.wav,
stereo [Moshi, user]) becomes an FDB-format clip for run_moshi_offline.py's FDB path: <dst>/<leaf>/<n>/input.wav = the user channel alone
(mono, 24 kHz; the Moshi channel is dropped, the model talks from frame 0 on its own), metadata.json with "timestamps" = [last line
start, last line end] and the laid-out lines (for the readings). Tasks = the leaves L1..L6.

  python -I pace/scripts/make_tree_probe_fdb.py --work $W/data/synth/trees_v1_probe --dst $W/data/synth/tree_probe_fdb_v1
"""
import argparse, json
from pathlib import Path

import numpy as np
import soundfile as sf

FPS = 12.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    W, D = Path(a.work), Path(a.dst)
    n_clip = 0; by = {}
    for side in ("me", "other"):
        for l in (W / f"train_tree_{side}.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l); p = Path(r["path"]); js = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            x, sr = sf.read(str(p), dtype="float32", always_2d=True)
            assert sr == 24000 and x.shape[1] == 2, (p, sr, x.shape)
            tid, leaf = js["tree"]["id"], js["tree"]["leaf"]
            n = int(tid.split("_")[1])
            d = D / leaf / str(n); d.mkdir(parents=True, exist_ok=True)
            sf.write(str(d / "input.wav"), x[:, 1], sr, subtype="PCM_16")
            lines = [{"key": e["key"], "who": e["who"], "tag": e.get("tag"), "start": round(e["start_f"] / FPS, 3), "end": round(e["end_f"] / FPS, 3), "last": bool(e.get("last"))}
                     for e in js["tree"]["lines"] if e.get("who") in ("user", "other")]
            last = next(e for e in lines if e["last"])
            meta = {"timestamps": [last["start"], last["end"]], "tree": tid, "leaf": leaf, "pair": js["tree"]["pair"], "expect": js["tree"]["expect"],
                    "lines": lines, "source": str(p), "duration": round(len(x) / sr, 3), "note": "design 41.13 free-talk probe: user channel only, the model talks from frame 0"}
            (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            n_clip += 1; by[leaf] = by.get(leaf, 0) + 1
    print(f"{n_clip} clips -> {D}: {dict(sorted(by.items()))}")


if __name__ == "__main__":
    main()
