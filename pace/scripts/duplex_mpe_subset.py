#!/usr/bin/env python3
"""Design 40.1 / 40.11: draw the 200-pair Duplex-MPE subset from the metadata only (no audio, no model output).

Rule (40.1): 200 scenes, both the explicit and the implicit version of each (400 streams), stratified proportionally over
12 strata = three- / four-person x T position (three tiers) x has an N4 or not, seed 42.

How the three stratifying attributes are read from the public manifests (Hugging Face ChengqianMa/Duplex-MPE, pinned
revision; written before any audio was downloaded):
  * persons: the scene's `n_speakers` (3 or 4 humans; 1,500 / 500 pairs, as the paper says).
  * T position: the paper's generation bucket (A2.2: T assigned to early-middle / middle / late-middle buckets in
    667 / 667 / 666 scenarios). The manifest has no bucket field; the bucket is the pair number mod 3, which gives exactly
    667 / 667 / 666 pairs and mean relative T positions .305 / .476 / .633 (trigger_index / (turns - 1)).
  * N4: "has an N4" is read as "has an N4 event after T", the paper's A2.2 count (968 scenarios), which is the number
    design 40.1 quotes for N4 ("968 个场景另有一处 ... N4"). Read literally as "any N4_Q turn", 1,910 of 2,000 pairs would
    have one; that split is reported below too but not used.
  * Attributes are taken from the explicit version of each pair (n_speakers is identical in both versions; the N4-after-T
    flag differs between the versions of a few pairs, counted in the output).
Allocation: 200 x stratum share, rounded down, the remaining picks to the largest remainders (ties: stratum order).
Draw: within each stratum, pair ids sorted, random.Random(42 + stratum number).sample. Strata in the order
(persons, tier, n4) = (3, 0, no), (3, 0, yes), ..., (4, 2, yes).

Usage: python -I duplex_mpe_subset.py --manifests DIR/manifests --inventory DIR/audio_inventory.json --dataset DIR/dataset.json \
           --revision SHA --out pace/results/duplex_mpe
Writes subset200.json (rule, strata table, pairs), subset200_scenarios.txt (400 scenario ids), subset200_audio.tsv
(path, sha256, bytes of every audio file the 400 streams need, with the duty preamble).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

N_PAIRS = 200
SEED = 42
TIERS = ("early-middle", "middle", "late-middle")


def n4_after_t(scene) -> bool:
    t = scene["trigger_index"]
    return any(x["event_type"] == "N4_Q" and i > t for i, x in enumerate(scene["turns"]))


def any_n4(scene) -> bool:
    return any(x["event_type"] == "N4_Q" for x in scene["turns"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = Path(a.manifests)
    raw = {side: (man / f"{side}.json").read_bytes() for side in ("explicit", "implicit")}
    sides = {side: {s["pair_id"]: s for s in json.loads(b.decode("utf-8"))} for side, b in raw.items()}
    E, I = sides["explicit"], sides["implicit"]
    assert set(E) == set(I) and len(E) == 2000
    pairs = sorted(E)

    def attrs(pid):
        s = E[pid]
        return (int(s["n_speakers"]), int(pid[-4:]) % 3, n4_after_t(s))

    tier_n = Counter(int(p[-4:]) % 3 for p in pairs)
    assert [tier_n[k] for k in range(3)] == [667, 667, 666], tier_n
    n4_mismatch = sum(n4_after_t(E[p]) != n4_after_t(I[p]) for p in pairs)
    spk_mismatch = sum(E[p]["n_speakers"] != I[p]["n_speakers"] for p in pairs)

    strata = [(sp, tier, n4) for sp in (3, 4) for tier in range(3) for n4 in (False, True)]
    members = {st: [p for p in pairs if attrs(p) == st] for st in strata}
    quota = {st: N_PAIRS * len(members[st]) / len(pairs) for st in strata}
    alloc = {st: int(quota[st]) for st in strata}
    rest = N_PAIRS - sum(alloc.values())
    for st in sorted(strata, key=lambda s: (-(quota[s] - int(quota[s])), strata.index(s)))[:rest]:
        alloc[st] += 1
    assert sum(alloc.values()) == N_PAIRS

    chosen, table = [], []
    for k, st in enumerate(strata):
        pick = sorted(random.Random(SEED + k).sample(members[st], alloc[st]))
        chosen += pick
        table.append({"stratum": k, "persons": st[0], "t_tier": TIERS[st[1]], "n4_after_t": st[2],
                      "pairs_total": len(members[st]), "quota": round(quota[st], 3), "drawn": alloc[st]})
    chosen = sorted(chosen)
    assert len(set(chosen)) == N_PAIRS

    inv = {x["path"]: x for x in json.loads(Path(a.inventory).read_text(encoding="utf-8"))}
    ds = json.loads(Path(a.dataset).read_text(encoding="utf-8"))
    need = {ds["preamble"]["path"]: {"sha256": ds["preamble"]["sha256"], "bytes": ds["preamble"]["bytes"]}}
    scen_ids, dur = [], []
    for side in ("explicit", "implicit"):
        for p in chosen:
            s = sides[side][p]
            scen_ids.append(s["scenario_id"])
            dur.append(sum(float(t["duration_s"]) for t in s["turns"]))
            for t in s["turns"]:
                need[t["audio_path"]] = {"sha256": inv[t["audio_path"]]["sha256"], "bytes": inv[t["audio_path"]]["bytes"]}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "design": "dialogue_test.md 40.1 / 40.11 (sealed external test 1)",
        "source": {"hf_dataset": "ChengqianMa/Duplex-MPE", "revision": a.revision, "dataset_version": ds.get("version"),
                   "manifest_sha256": {side: hashlib.sha256(b).hexdigest() for side, b in raw.items()}},
        "rule": {"pairs": N_PAIRS, "seed": SEED, "strata": "n_speakers x T tier (pair number mod 3 = paper's generation bucket) "
                 "x N4 after T (explicit version)", "allocation": "proportional, floor + largest remainder",
                 "draw": "random.Random(42 + stratum).sample over sorted pair ids"},
        "checks": {"tier_counts": [tier_n[k] for k in range(3)], "pairs_n4_after_t": sum(n4_after_t(E[p]) for p in pairs),
                   "pairs_any_n4": sum(any_n4(E[p]) for p in pairs), "n4_after_t_differs_between_versions": n4_mismatch,
                   "n_speakers_differs_between_versions": spk_mismatch},
        "strata": table,
        "subset": {"pairs": len(chosen), "streams": len(scen_ids), "audio_files": len(need),
                   "audio_bytes": sum(v["bytes"] for v in need.values()),
                   "human_audio_s_total": round(sum(dur), 1), "human_audio_s_mean": round(sum(dur) / len(dur), 2),
                   "persons": dict(Counter(E[p]["n_speakers"] for p in chosen)),
                   "tiers": dict(Counter(TIERS[int(p[-4:]) % 3] for p in chosen)),
                   "n4_after_t": sum(n4_after_t(E[p]) for p in chosen)},
        "pairs": chosen,
    }
    (out / "subset200.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (out / "subset200_scenarios.txt").write_text("\n".join(scen_ids) + "\n", encoding="utf-8")
    (out / "subset200_audio.tsv").write_text("".join(f"{p}\t{v['sha256']}\t{v['bytes']}\n" for p, v in sorted(need.items())),
                                             encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("checks", "strata", "subset")}, indent=1))


if __name__ == "__main__":
    main()
