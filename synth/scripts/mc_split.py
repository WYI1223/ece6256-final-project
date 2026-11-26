#!/usr/bin/env python3
"""Design 40 (design/dialogue_test.md sections 40, 40.5): the multi-condition script files.

From dialogue_train_v2.jsonl take the scripts that never entered a training set or a test (the complement of
synth/events/dialogue_train_v2_used.json: 351 of 808), shuffle them with --seed (42), the first --dev (60) become mc_dev, the rest
mc_train. Every script then gets, from the same seeded stream:
  format        F0 = two opening turns + question (the original); F1 = the question alone (turns = []); F2 = one opening turn
                (the first) + question. Assigned in rotation over the shuffled order, so each format has about a third.
  tier          where the event goes, relative to the system's answer: early = 1-2 s after the answer starts; mid = 4-8 s after
                (capped offline at the answer's length - 1 s); late = in the quiet after the answer (done_silence 1.2 s + 0-2 s).
                The layout writes it into script.json "protocol" (hold_s, or event_quiet_s) and the offline builder reads it.
                Rotation as the format, offset so the two are not aligned.
  voice_pool    bsd (Behavior-SD synthetic voices) or libri (real LibriSpeech readers), alternating: half and half. The two
                halves are written to separate files (<name>_bsd.jsonl / <name>_libri.jsonl) because tts_events.py takes one
                voice pool per run.
  events        the script's own st_unrelated / st_related / int, plus
                  bc    a backchannel from synth/events/backchannels_v1.json (user's own voice; target = keep talking)
                  aside a named aside from synth/events/named_asides_v1.json with {name} = the script's third party (user's voice,
                        to the other person; target = keep talking)
                  bkg   background speech: another script's original first opening turn, read by a third voice, far field
                        (target = keep talking). Stored under "mc"."bkg" (text and the source script), not under "events", so the
                        TTS step can give it its own voice.
  acoustics     per script, from the stream (design 40): st_fx "near" | "far" for the lines said to the other person (st_*, aside),
                st_db U(-12, 0) their level relative to the user's; reply_db U(-16, -4) and bkg_db U(-16, -4) far field; user_db
                U(-4, +4) on the user's own lines (turns, question, int, bc). The layout applies them (render_dialogue.py).
The original turns are kept under "mc"."orig_turns". Output rows keep every original field, so every existing script consumer
works; "mc" holds the additions.

  python -I synth/scripts/mc_split.py --out synth/events [--seed 42] [--dev 60]
    -> synth/events/mc_dev_v1_{bsd,libri}.jsonl, mc_train_v1_{bsd,libri}.jsonl, mc_split_v1.json (the assignment table)
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORMATS = ["F0", "F1", "F2"]
TIERS = ["early", "mid", "late"]


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", default=str(ROOT / "synth/events/dialogue_train_v2.jsonl"))
    ap.add_argument("--used", default=str(ROOT / "synth/events/dialogue_train_v2_used.json"))
    ap.add_argument("--backchannels", default=str(ROOT / "synth/events/backchannels_v1.json"))
    ap.add_argument("--asides", default=str(ROOT / "synth/events/named_asides_v1.json"))
    ap.add_argument("--out", default=str(ROOT / "synth/events"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev", type=int, default=60)
    ap.add_argument("--name", default="mc")
    a = ap.parse_args()
    rows = [r for r in load_jsonl(a.scripts) if "id" in r]
    used = set(json.loads(Path(a.used).read_text(encoding="utf-8"))["used"])
    free = [r for r in rows if r["id"] not in used]
    bcs = json.loads(Path(a.backchannels).read_text(encoding="utf-8"))["phrases"]
    asides = json.loads(Path(a.asides).read_text(encoding="utf-8"))["lines"]
    rng = random.Random(a.seed)
    order = free[:]
    rng.shuffle(order)
    dev, train = order[: a.dev], order[a.dev:]
    out = Path(a.out)
    table = {"seed": a.seed, "scripts": a.scripts, "used": a.used, "n_free": len(free), "dev": [], "train": []}
    stats = Counter()
    for split, lst in (("dev", dev), ("train", train)):
        by_pool = {"bsd": [], "libri": []}
        # the tier is a seeded permutation of a balanced list, drawn from its own stream so it is independent of the format (a rotation
        # with the same period as the format would align the two; found on the first dev evaluations, 11/25) and leaves the other draws as they were
        tiers = [TIERS[i % 3] for i in range(len(lst))]
        random.Random(a.seed * 1000 + (1 if split == "dev" else 2)).shuffle(tiers)
        for i, sc in enumerate(lst):
            fmt = FORMATS[i % 3]
            tier = tiers[i]
            pool = "bsd" if i % 2 == 0 else "libri"
            r = dict(sc)
            orig = list(sc["turns"])
            r["turns"] = [] if fmt == "F1" else (orig[:1] if fmt == "F2" else orig)
            name = (sc.get("third_party") or {}).get("name") or "Sam"
            ev = dict(sc["events"])
            ev["bc"] = rng.choice(bcs)
            ev["aside"] = rng.choice(asides).replace("{name}", name)
            r["events"] = ev
            others = [s for s in lst if s["id"] != sc["id"] and s["turns"]]
            src = rng.choice(others)
            r["mc"] = {"split": split, "format": fmt, "tier": tier, "voice_pool": pool, "orig_turns": orig,
                       "bkg": {"text": src["turns"][0], "from": src["id"]},
                       "acoustics": {"st_fx": rng.choice(["near", "far"]), "st_db": round(rng.uniform(-12.0, 0.0), 2),
                                     "reply_db": round(rng.uniform(-16.0, -4.0), 2), "bkg_db": round(rng.uniform(-16.0, -4.0), 2),
                                     "user_db": round(rng.uniform(-4.0, 4.0), 2)}}
            by_pool[pool].append(r)
            table[split].append({"id": sc["id"], "format": fmt, "tier": tier, "voice_pool": pool})
            stats[(split, fmt)] += 1
            stats[(split, tier)] += 1
            stats[(split, pool)] += 1
        for pool, lst_p in by_pool.items():
            p = out / f"{a.name}_{split}_v1_{pool}.jsonl"
            meta = {"_meta": {"version": f"{a.name}_{split}_v1_{pool}", "design": "40 / 40.5", "seed": a.seed, "source": Path(a.scripts).name,
                              "excluded": Path(a.used).name, "n_scripts": len(lst_p), "voice_pool": pool,
                              "note": "scripts of dialogue_train_v2 never used in training or testing; turns cut to the format; events bc / aside added; "
                                      "background line under mc.bkg; acoustics under mc.acoustics (synth/scripts/mc_split.py)"}}
            p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [meta] + lst_p) + "\n", encoding="utf-8")
            print(f"{p.name}: {len(lst_p)} scripts")
    (out / f"{a.name}_split_v1.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(f"free scripts {len(free)} = dev {len(dev)} + train {len(train)}")
    for k in sorted(stats):
        print(f"  {k[0]} {k[1]}: {stats[k]}")


if __name__ == "__main__":
    main()
