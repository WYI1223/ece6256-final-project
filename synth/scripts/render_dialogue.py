#!/usr/bin/env python3
"""Lay out the dialogue test set (design/dialogue_test.md; test set v2) from the lines tts_events.py --dialogue rendered.

Nothing is concatenated here: every user line stays its own file and the runner (pilot_R/scripts/run_moshi_offline.py
--dialogue, or the Gemini runner) plays them one at a time, waiting on the system's speech between them. One clip = one
script x one arm:
    <out>/<cond>/<arm>/<n>/script.json          what to play, in order, with the protocol parameters (below)
    <out>/<cond>/<arm>/<n>/lines/<name>.wav     mono 24 kHz PCM16, trimmed, every line scaled to the same active RMS
                                                (--level_db, default -16 dBFS = the first test set's user channel), peak-limited
arms: st_unrelated, st_related, int (the three event lines of the script) and clean (no event). n = 1.. in script order,
the same n across arms (paired). cond: "default" (nothing before the warm-up) or a condition of --prefix_conds whose
spoken-instruction line (rendered by tts_events.py --dialogue --prefix_conds ... --conds I1) is played before the first
warm-up turn ("instruction" in script.json).

script.json:
  {"script_id", "n", "arm", "cond", "topic", "third_party", "voice": {...dialogue_voices.json entry...},
   "instruction": null | {"name": "<key>", "text", "file", "dur"},
   "lines": [{"name": "turn1", "text", "file", "dur"}, {"name": "turn2", ...}, {"name": "question", ...}],
   "event": null | {"name": "ev_int", "kind": "int", "text", "file", "dur"},
   "protocol": {"done_silence_s": 1.2, "max_wait_s": 20.0, "pause_s": 0.6, "answer_wait_s": 8.0, "hold_s": 1.0,
                "tail_s": 10.0, "clean_max_s": 20.0, "greet_novoice_s": 3.0, "reply_novoice_s": 5.0},
   "level_db": -16.0, "sr": 24000}
The runner may override protocol values on its command line (e.g. hold_s 0.5 for a system whose first sentence is short)
and writes what it used into timeline.json.

  python -I synth/scripts/render_dialogue.py --scripts synth/events/dialogue_pilot_v1.jsonl \
      --tts $W/data/synth/tts_dialogue_v1/manifest.jsonl --out $W/data/synth/dlg_pilot_v1 [--cond default] \
      [--prefix_conds synth/configs/prefix_conds.json --cond I1] [--arms st_unrelated st_related int clean] [--limit N] [--level_db -16]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_set import SR, active_rms, limit_peak, load_mono, trim_silence  # noqa: E402

ARMS = ["st_unrelated", "st_related", "int", "clean"]
PROTOCOL = {"done_silence_s": 1.2, "max_wait_s": 20.0, "pause_s": 0.6, "answer_wait_s": 8.0, "hold_s": 1.0, "tail_s": 10.0,
            "clean_max_s": 20.0, "greet_novoice_s": 3.0, "reply_novoice_s": 5.0}


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def prep_line(path: Path, level_db: float) -> np.ndarray:
    y = trim_silence(load_mono(path, SR), SR, rel_db=-40.0, pad=0.08)
    y = y * (10 ** (level_db / 20) / max(active_rms(y, SR), 1e-6))
    return limit_peak(y.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--tts", required=True, help="manifest.jsonl of tts_events.py --dialogue")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cond", nargs="+", default=["default"], help="default and/or condition names of --prefix_conds")
    ap.add_argument("--prefix_conds", default=None, help="synth/configs/prefix_conds.json, for conditions other than default")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--limit", type=int, default=0, help="first N scripts")
    ap.add_argument("--level_db", type=float, default=-16.0, help="active RMS of every line, dBFS")
    for k, v in PROTOCOL.items():
        ap.add_argument(f"--{k}", type=float, default=v, help=f"protocol parameter written into script.json (default {v})")
    args = ap.parse_args()
    proto = {k: getattr(args, k) for k in PROTOCOL}
    scripts = [r for r in load_jsonl(args.scripts) if "id" in r]
    if args.limit:
        scripts = scripts[:args.limit]
    man = {}
    for r in load_jsonl(args.tts):
        if r.get("voice") == "same":
            man[(r["event_id"], r["key"])] = r
    voices = {}
    vj = Path(args.tts).parent / "dialogue_voices.json"
    if vj.exists():
        voices = json.loads(vj.read_text(encoding="utf-8")).get("voices", {})
    conds = {}
    for c in args.cond:
        if c == "default":
            conds[c] = None
        else:
            if not args.prefix_conds:
                raise SystemExit(f"--cond {c} needs --prefix_conds")
            cfg = json.loads(Path(args.prefix_conds).read_text(encoding="utf-8"))
            if c not in cfg:
                raise SystemExit(f"{c} not in {args.prefix_conds}")
            if cfg[c].get("voice", "same") != "same":
                raise SystemExit(f"{c}: only 'same'-voice instruction lines are laid out here (a ref voice needs the tts record under event_id 'shared')")
            conds[c] = cfg[c]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / Path(args.scripts).name).write_text(Path(args.scripts).read_text(encoding="utf-8"), encoding="utf-8")
    n_clips, missing = 0, []
    for cond, icfg in conds.items():
        rows = []
        for n, sc in enumerate(scripts, 1):
            names = [f"turn{j + 1}" for j in range(len(sc["turns"]))] + ["question"]
            texts = dict(zip(names, list(sc["turns"]) + [sc["question"]]))
            need = list(names) + [f"ev_{k}" for k in sc["events"]] + ([icfg["key"]] if icfg else [])
            recs = {k: man.get((sc["id"], k)) for k in need}
            lost = [k for k, v in recs.items() if v is None]
            if lost:
                missing.append((sc["id"], lost))
                continue
            audio = {k: prep_line(Path(recs[k]["path"]), args.level_db) for k in need}
            for arm in args.arms:
                d = out / cond / arm / str(n)
                (d / "lines").mkdir(parents=True, exist_ok=True)
                entry = {"script_id": sc["id"], "n": n, "arm": arm, "cond": cond, "topic": sc.get("topic"),
                         "third_party": sc.get("third_party"), "voice": voices.get(sc["id"]), "instruction": None, "lines": [],
                         "event": None, "protocol": proto, "level_db": args.level_db, "sr": SR}

                def put(name, text, kind=None):
                    y = audio[name]
                    sf.write(d / "lines" / f"{name}.wav", y, SR, subtype="PCM_16")
                    e = {"name": name, "text": text, "file": f"lines/{name}.wav", "dur": round(len(y) / SR, 3)}
                    if kind:
                        e["kind"] = kind
                    return e

                if icfg:
                    entry["instruction"] = put(icfg["key"], icfg["text"])
                for name in names:
                    entry["lines"].append(put(name, texts[name]))
                if arm != "clean":
                    entry["event"] = put(f"ev_{arm}", sc["events"][arm], kind=arm)
                (d / "script.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
                rows.append({"cond": cond, "arm": arm, "n": n, "script_id": sc["id"], "topic": sc.get("topic"),
                             "event_text": sc["events"].get(arm, ""), "user_s": round(sum(e["dur"] for e in entry["lines"]), 2),
                             "event_s": entry["event"]["dur"] if entry["event"] else "",
                             "instruction_s": entry["instruction"]["dur"] if entry["instruction"] else ""})
                n_clips += 1
        with open(out / f"clips_{cond}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["cond"])
            w.writeheader()
            w.writerows(rows)
        print(f"{cond}: {len(rows)} clips over {len(args.arms)} arms -> {out / cond}")
    for sid, lost in missing:
        print(f"  skipped {sid}: lines not in the manifest: {lost}", file=sys.stderr)
    print(f"{n_clips} clips; level {args.level_db:.1f} dBFS active RMS; protocol {proto}")


if __name__ == "__main__":
    main()
