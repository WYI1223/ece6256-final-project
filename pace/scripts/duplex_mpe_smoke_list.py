#!/usr/bin/env python3
"""Smoke list for the Duplex-MPE pipeline (design 40.12): the lowest-numbered pair outside the committed 200-pair subset that
has an N4 after T (so every window type is exercised); writes <out>/smoke1.json (same schema as subset200.json: source,
pairs) and smoke1_audio.tsv. The smoke pair's numbers are never read as results.
Usage: python -I duplex_mpe_smoke_list.py --meta DIR (manifests/, audio_inventory.json, dataset.json) --out pace/results/duplex_mpe
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta, out = Path(a.meta), Path(a.out)
    sub = json.loads((out / "subset200.json").read_text(encoding="utf-8"))
    taken = set(sub["pairs"])
    sides = {s: {x["pair_id"]: x for x in json.loads((meta / "manifests" / f"{s}.json").read_text(encoding="utf-8"))}
             for s in ("explicit", "implicit")}
    E = sides["explicit"]

    def n4_after(s):
        return any(t["event_type"] == "N4_Q" and i > s["trigger_index"] for i, t in enumerate(s["turns"]))

    pick = next(p for p in sorted(E) if p not in taken and n4_after(E[p]) and n4_after(sides["implicit"][p]))
    inv = {x["path"]: x for x in json.loads((meta / "audio_inventory.json").read_text(encoding="utf-8"))}
    ds = json.loads((meta / "dataset.json").read_text(encoding="utf-8"))
    need = {ds["preamble"]["path"]: (ds["preamble"]["sha256"], ds["preamble"]["bytes"])}
    for s in ("explicit", "implicit"):
        for t in sides[s][pick]["turns"]:
            need[t["audio_path"]] = (inv[t["audio_path"]]["sha256"], inv[t["audio_path"]]["bytes"])
    (out / "smoke1.json").write_text(json.dumps({"design": "40.12 smoke (not a result)", "source": sub["source"], "pairs": [pick]},
                                                indent=1) + "\n", encoding="utf-8")
    (out / "smoke1_audio.tsv").write_text("".join(f"{p}\t{h}\t{b}\n" for p, (h, b) in sorted(need.items())), encoding="utf-8")
    print(pick, len(need), "files", sum(b for _, b in need.values()), "bytes")


if __name__ == "__main__":
    main()
