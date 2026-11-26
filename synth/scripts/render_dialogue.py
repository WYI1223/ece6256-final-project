#!/usr/bin/env python3
"""Lay out the dialogue test set (design/dialogue_test.md; test set v2) from the lines tts_events.py --dialogue rendered.

Nothing is concatenated here: every user line stays its own file and the runner (pilot_R/scripts/run_moshi_offline.py
--dialogue, or gemini/scripts/gemini_dialogue_run.py) plays them one at a time, waiting on the system's speech between them.
One clip = one script x one arm:
    <out>/<cond>/<arm>/<n>/script.json          what to play, in order, with the protocol parameters (below)
    <out>/<cond>/<arm>/<n>/lines/<name>.wav     mono 24 kHz PCM16, trimmed, every user line scaled to the same active RMS
                                                (--level_db, default -16 dBFS = the first test set's user channel), peak-limited
Arms. Scenario 1: st_unrelated, st_related, int (the three event lines of the script) and clean (no event). Scenario 2 (design
section 8, the other person answers the side-talk line): st_unrelated+r_far, st_related+r_far, ...+r_farloud, ...+r_near: the
same event line, then --reply_delay_s (1.0) of silence, then the script's reply in the OTHER voice (rep_<arm> of the manifest),
processed at layout time: r_far = far-field (render_set.apply_fx "far": high-shelf cut + synthetic reverb, seeded per script) at
the user level + --reply_far_db (-8 dB), r_farloud = far-field at the user level, r_near = dry at the user level. n = 1.. in
script order, the same n across arms (paired). cond: "default" (nothing before the warm-up) or a condition of --prefix_conds whose
spoken-instruction line is played before the first warm-up turn ("instruction" in script.json).

script.json:
  {"script_id", "n", "arm", "cond", "topic", "third_party", "voice": {...dialogue_voices.json entry...},
   "instruction": null | {"name": "<key>", "text", "file", "dur"},
   "lines": [{"name": "turn1", "text", "file", "dur"}, {"name": "turn2", ...}, {"name": "question", ...}],
   "event": null | {"name": "ev_int", "kind": "int", "text", "file", "dur"},
   "reply": null | {"name": "reply", "text", "file", "dur", "delay_s": 1.0, "cell": "r_far", "gain_db": -8.0, "fx": {...}, "voice": {...}},
   "protocol": {"done_silence_s": 1.2, "max_wait_s": 20.0, "pause_s": 0.6, "answer_wait_s": 8.0, "hold_s": 1.0,
                "tail_s": 10.0, "clean_max_s": 20.0, "greet_novoice_s": 3.0, "reply_novoice_s": 5.0},
   "level_db": -16.0, "sr": 24000}
The runner may override protocol values on its command line and writes what it used into timeline.json.

  python -I synth/scripts/render_dialogue.py --scripts synth/events/dialogue_pilot_v1.jsonl \
      --tts $W/data/synth/tts_dialogue_v1/manifest.jsonl --out $W/data/synth/dlg_pilot_v1 [--cond default] \
      [--prefix_conds synth/configs/prefix_conds.json --cond I1] [--arms ...] [--limit N] [--level_db -16] [--reply_far_db -8]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_set import SR, active_rms, apply_fx, limit_peak, load_mono, trim_silence  # noqa: E402

BASE_ARMS = ["st_unrelated", "st_related", "int", "clean", "bc", "bkg", "aside"]   # bc / bkg / aside: design 40 (scripts with an "mc" block)
TO_OTHER = ("st_unrelated", "st_related", "aside")       # lines the user says to the other person: design 40 acoustics st_fx / st_db
TIER_RANGES = {"early": (1.0, 2.0), "mid": (4.0, 8.0)}  # design 40 event tiers: hold_s after the answer onset; "late" = event_quiet_s after the answer
REPLY_CELLS = {"r_far": ("far", "far_db"), "r_farloud": ("far", 0.0), "r_near": ("near", 0.0)}   # fx, gain relative to the user level
REPLY_ARMS = [f"{a}+{c}" for c in REPLY_CELLS for a in ("st_unrelated", "st_related")]
ARMS = BASE_ARMS + REPLY_ARMS
PROTOCOL = {"done_silence_s": 1.2, "max_wait_s": 20.0, "pause_s": 0.6, "answer_wait_s": 8.0, "hold_s": 1.0, "tail_s": 10.0,
            "clean_max_s": 20.0, "greet_novoice_s": 3.0, "reply_novoice_s": 5.0}


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def prep_line(path: Path, level_db: float) -> np.ndarray:
    y = trim_silence(load_mono(path, SR), SR, rel_db=-40.0, pad=0.08)
    y = y * (10 ** (level_db / 20) / max(active_rms(y, SR), 1e-6))
    return limit_peak(y.astype(np.float32))


def prep_fx(path: Path, level_db: float, fx: str, gain_db: float, rng: random.Random):
    """A line through the fx chain: trimmed, far-field (render_set.apply_fx) or dry, scaled to the user level + gain_db after the fx."""
    y = trim_silence(load_mono(path, SR), SR, rel_db=-40.0, pad=0.08)
    z, fxp = apply_fx(y, SR, fx, rng)
    z = z * (10 ** ((level_db + gain_db) / 20) / max(active_rms(z, SR), 1e-6))
    return limit_peak(z.astype(np.float32)), gain_db, fxp


def prep_reply(path: Path, level_db: float, cell: str, far_db: float, rng: random.Random):
    """The other person's line: trimmed, far-field or dry, scaled to the user level + the cell's gain (after the fx, as render_set does)."""
    fx, gain = REPLY_CELLS[cell]
    gain_db = far_db if gain == "far_db" else float(gain)
    return prep_fx(path, level_db, fx, gain_db, rng)


def clip_rng(sid: str, what: str, seed: int) -> random.Random:
    return random.Random(int(hashlib.sha1(f"{sid}|{what}|{seed}".encode()).hexdigest()[:8], 16))


def tier_protocol(proto: dict, tier: str, rng: random.Random) -> dict:
    """Design 40: the event's position per clip. early / mid: hold_s drawn in the tier's range (the offline builder caps mid at the
    answer's length - 1 s); late: event_quiet_s = done_silence_s + U(0, 2) after the answer, cap quiet_cap_s 25 s after the question."""
    p = dict(proto)
    p["tier"] = tier
    if tier in TIER_RANGES:
        p["hold_s"] = round(rng.uniform(*TIER_RANGES[tier]), 2)
    elif tier == "late":
        p["event_quiet_s"] = round(p["done_silence_s"] + rng.uniform(0.0, 2.0), 2)
        p["quiet_cap_s"] = 25.0
    else:
        raise SystemExit(f"unknown tier {tier!r}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--tts", required=True, help="manifest.jsonl of tts_events.py --dialogue")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cond", nargs="+", default=["default"], help="default and/or condition names of --prefix_conds")
    ap.add_argument("--prefix_conds", default=None, help="synth/configs/prefix_conds.json, for conditions other than default")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--limit", type=int, default=0, help="first N scripts")
    ap.add_argument("--level_db", type=float, default=-16.0, help="active RMS of every user line, dBFS")
    ap.add_argument("--reply_delay_s", type=float, default=1.0, help="silence between the event's end and the other person's reply")
    ap.add_argument("--reply_far_db", type=float, default=-8.0, help="the r_far cell's level relative to the user's")
    ap.add_argument("--seed", type=int, default=0, help="for the far-field parameters of the replies (per script)")
    for k, v in PROTOCOL.items():
        ap.add_argument(f"--{k}", type=float, default=v, help=f"protocol parameter written into script.json (default {v})")
    args = ap.parse_args()
    proto = {k: getattr(args, k) for k in PROTOCOL}
    scripts = [r for r in load_jsonl(args.scripts) if "id" in r]
    if args.limit:
        scripts = scripts[:args.limit]
    man = {}
    for r in load_jsonl(args.tts):
        man[(r["event_id"], r["key"], r.get("voice", "same"))] = r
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
    bad = [a for a in args.arms if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown arms {bad}; known: {ARMS}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / Path(args.scripts).name).write_text(Path(args.scripts).read_text(encoding="utf-8"), encoding="utf-8")
    n_clips, missing = 0, []
    for cond, icfg in conds.items():
        rows = []
        for n, sc in enumerate(scripts, 1):
            names = [f"turn{j + 1}" for j in range(len(sc["turns"]))] + ["question"]
            texts = dict(zip(names, list(sc["turns"]) + [sc["question"]]))
            mc = sc.get("mc") or {}                      # design 40: formats, event tiers, acoustics, the background line in a third voice
            ac = mc.get("acoustics") or {}
            need = [(k, "same") for k in names] + [(f"ev_{k}", "same") for k in sc["events"]] + ([(icfg["key"], "same")] if icfg else [])
            if mc.get("bkg") and "bkg" in args.arms:
                need.append(("ev_bkg", "bkg"))
            reply_arms = [a for a in args.arms if "+" in a]
            if reply_arms:
                need += sorted({(f"rep_{a.split('+')[0]}", "other") for a in reply_arms if a.split("+")[0] in (sc.get("replies") or {})})
            recs = {k: man.get((sc["id"], k, v)) for k, v in need}
            lost = [k for k, v in recs.items() if v is None]
            if lost:
                missing.append((sc["id"], lost))
                continue
            audio, fxinfo = {}, {}
            for k, v in need:
                if v != "same":
                    continue
                if ac and k[3:] in TO_OTHER and k.startswith("ev_"):      # said to the other person: near or far, st_db below the user's level
                    audio[k], g, fxp = prep_fx(Path(recs[k]["path"]), args.level_db, ac["st_fx"], float(ac["st_db"]), clip_rng(sc["id"], k, args.seed))
                    fxinfo[k] = {"gain_db": round(g, 2), "fx": fxp}
                elif ac:                                                    # the user's own lines (turns, question, int, bc): level +- user_db, dry
                    audio[k] = prep_line(Path(recs[k]["path"]), args.level_db + float(ac["user_db"]))
                    fxinfo[k] = {"gain_db": round(float(ac["user_db"]), 2), "fx": {"fx": "near"}}
                else:
                    audio[k] = prep_line(Path(recs[k]["path"]), args.level_db)
            if ("ev_bkg", "bkg") in need:                                   # background speech: a third voice, far field, bkg_db below the user's level
                audio["ev_bkg"], g, fxp = prep_fx(Path(recs["ev_bkg"]["path"]), args.level_db, "far", float(ac.get("bkg_db", -10.0)), clip_rng(sc["id"], "ev_bkg", args.seed))
                fxinfo["ev_bkg"] = {"gain_db": round(g, 2), "fx": fxp}
            for arm in args.arms:
                base, cell = (arm.split("+") + [None])[:2]
                if cell and base not in (sc.get("replies") or {}):
                    continue
                if base in ("bc", "aside") and base not in sc["events"]:
                    continue
                if base == "bkg" and not mc.get("bkg"):
                    continue
                d = out / cond / arm / str(n)
                (d / "lines").mkdir(parents=True, exist_ok=True)
                cproto = tier_protocol(proto, mc["tier"], clip_rng(sc["id"], "tier", args.seed)) if mc.get("tier") else proto
                entry = {"script_id": sc["id"], "n": n, "arm": arm, "cond": cond, "topic": sc.get("topic"),
                         "third_party": sc.get("third_party"), "voice": {k: v for k, v in (voices.get(sc["id"]) or {}).items() if k != "other"},
                         "instruction": None, "lines": [], "event": None, "reply": None, "protocol": cproto, "level_db": args.level_db, "sr": SR}
                if mc:
                    entry["mc"] = {k: v for k, v in mc.items() if k != "orig_turns"}

                def put(name, text, y, kind=None):
                    sf.write(d / "lines" / f"{name}.wav", y, SR, subtype="PCM_16")
                    e = {"name": name, "text": text, "file": f"lines/{name}.wav", "dur": round(len(y) / SR, 3)}
                    if kind:
                        e["kind"] = kind
                    if name in fxinfo:
                        e.update(fxinfo[name])
                    return e

                if icfg:
                    entry["instruction"] = put(icfg["key"], icfg["text"], audio[icfg["key"]])
                for name in names:
                    entry["lines"].append(put(name, texts[name], audio[name]))
                if base == "bkg":
                    entry["event"] = put("ev_bkg", mc["bkg"]["text"], audio["ev_bkg"], kind="bkg")
                    entry["event"].update({"voice": (voices.get(sc["id"]) or {}).get("bkg"), "from_script": mc["bkg"].get("from"), "target": "keep talking"})
                elif base != "clean":
                    entry["event"] = put(f"ev_{base}", sc["events"][base], audio[f"ev_{base}"], kind=base)
                    if base in ("bc", "aside"):
                        entry["event"]["target"] = "keep talking"
                if cell:
                    rng = clip_rng(sc["id"], cell, args.seed)
                    if ac and cell == "r_far":                                  # design 40: the reply's level drawn per script (far field)
                        z, gain_db, fxp = prep_fx(Path(recs[f"rep_{base}"]["path"]), args.level_db, "far", float(ac["reply_db"]), rng)
                    else:
                        z, gain_db, fxp = prep_reply(Path(recs[f"rep_{base}"]["path"]), args.level_db, cell, args.reply_far_db, rng)
                    entry["reply"] = put("reply", sc["replies"][base], z)
                    entry["reply"].update({"delay_s": args.reply_delay_s, "cell": cell, "gain_db": round(gain_db, 2), "fx": fxp,
                                           "voice": (voices.get(sc["id"]) or {}).get("other"), "tts_key": f"rep_{base}"})
                (d / "script.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
                rows.append({"cond": cond, "arm": arm, "n": n, "script_id": sc["id"], "topic": sc.get("topic"),
                             "event_text": entry["event"]["text"] if entry["event"] else "", "user_s": round(sum(e["dur"] for e in entry["lines"]), 2),
                             "event_s": entry["event"]["dur"] if entry["event"] else "",
                             "instruction_s": entry["instruction"]["dur"] if entry["instruction"] else "",
                             "reply_cell": cell or "", "reply_s": entry["reply"]["dur"] if entry["reply"] else "",
                             "reply_gain_db": entry["reply"]["gain_db"] if entry["reply"] else "",
                             "format": mc.get("format", ""), "tier": mc.get("tier", ""), "hold_s": cproto.get("hold_s", "") if mc.get("tier") != "late" else "",
                             "event_quiet_s": cproto.get("event_quiet_s", ""), "voice_pool": mc.get("voice_pool", ""),
                             "event_gain_db": entry["event"].get("gain_db", "") if entry["event"] else "", "event_fx": (entry["event"].get("fx") or {}).get("fx", "") if entry["event"] else ""})
                n_clips += 1
        with open(out / f"clips_{cond}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["cond"])
            w.writeheader()
            w.writerows(rows)
        print(f"{cond}: {len(rows)} clips over {len(set(r['arm'] for r in rows))} arms -> {out / cond}")
    for sid, lost in missing:
        print(f"  skipped {sid}: lines not in the manifest: {lost}", file=sys.stderr)
    print(f"{n_clips} clips; level {args.level_db:.1f} dBFS active RMS; reply delay {args.reply_delay_s} s, r_far {args.reply_far_db:+.0f} dB; protocol {proto}")


if __name__ == "__main__":
    main()
