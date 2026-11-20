#!/usr/bin/env python3
"""Lay out the ambiguity pairs (design/dialogue_test.md section 22, kanban P13) from the lines tts_events.py --dialogue rendered
for synth/scripts/build_ambiguity_scripts.py's scripts. Same clip format as render_dialogue.py (the runner plays the lines one at
a time under the scheduler), two arms per pair with the same n:
    <out>/default/<arm>/<n>/script.json, lines/*.wav       arm = ctx_me (context A) | ctx_other (context B)
Per clip: lines turn1 (identical in both arms) and turn2 (context A's or B's second user line), the event line ev_amb (identical
audio in both arms), and the other person's line as "reply" where the script's arm spec says so (ctx_other always; ctx_me in
the 8 announced pairs, where the other person reads the note in both contexts): far-field as the test set's r_far cell (the same
fx draw for both arms of a pair), --reply_delay_s (1.0) after the second line. protocol carries "mode": "ambiguity" with quiet_s
(0.6) and quiet_cap_s (12.0): the scheduler plays the event once the previous speaker is done and Moshi has been quiet quiet_s.

  python -I synth/scripts/render_ambiguity.py --scripts synth/events/ambiguity_v0_scripts.jsonl \
      --tts $W/data/synth/tts_ambiguity_v0/manifest.jsonl --out $W/data/synth/ambig_v0 [--limit N] [--level_db -16]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_dialogue import PROTOCOL, load_jsonl, prep_line, prep_reply  # noqa: E402
from render_set import SR  # noqa: E402

ARMS = ["ctx_me", "ctx_other"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", required=True, help="synth/scripts/build_ambiguity_scripts.py output")
    ap.add_argument("--tts", required=True, help="manifest.jsonl of tts_events.py --dialogue on those scripts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--limit", type=int, default=0, help="first N pairs")
    ap.add_argument("--level_db", type=float, default=-16.0, help="active RMS of every user line, dBFS")
    ap.add_argument("--reply_delay_s", type=float, default=1.0, help="silence between the second line's end and the other person's line")
    ap.add_argument("--reply_far_db", type=float, default=-8.0, help="the other person's level relative to the user's (r_far)")
    ap.add_argument("--seed", type=int, default=0, help="for the far-field parameters (per pair)")
    ap.add_argument("--quiet_s", type=float, default=0.6, help="the model's quiet spell that triggers the event")
    ap.add_argument("--quiet_cap_s", type=float, default=12.0, help="the event plays regardless this long after the wait began")
    for k, v in PROTOCOL.items():
        ap.add_argument(f"--{k}", type=float, default=v, help=f"protocol parameter written into script.json (default {v})")
    args = ap.parse_args()
    proto = {k: getattr(args, k) for k in PROTOCOL}
    proto.update({"mode": "ambiguity", "quiet_s": args.quiet_s, "quiet_cap_s": args.quiet_cap_s})
    bad = [a for a in args.arms if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown arms {bad}; known: {ARMS}")
    scripts = [r for r in load_jsonl(args.scripts) if "id" in r]
    if args.limit:
        scripts = scripts[:args.limit]
    man = {(r["event_id"], r["key"], r.get("voice", "same")): r for r in load_jsonl(args.tts)}
    vj = Path(args.tts).parent / "dialogue_voices.json"
    voices = json.loads(vj.read_text(encoding="utf-8")).get("voices", {}) if vj.exists() else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / Path(args.scripts).name).write_text(Path(args.scripts).read_text(encoding="utf-8"), encoding="utf-8")
    rows, missing, n_clips = [], [], 0
    for n, sc in enumerate(scripts, 1):
        same = list(sc["lines"].keys())
        other = [f"rep_{k}" for k in sc["replies"]]
        recs = {k: man.get((sc["id"], k, "same")) for k in same}
        recs.update({k: man.get((sc["id"], k, "other")) for k in other})
        lost = [k for k, v in recs.items() if v is None]
        if lost:
            missing.append((sc["id"], lost))
            continue
        audio = {k: prep_line(Path(recs[k]["path"]), args.level_db) for k in same}
        rng = random.Random(int(hashlib.sha1(f"{sc['id']}|r_far|{args.seed}".encode()).hexdigest()[:8], 16))
        z, gain_db, fxp = prep_reply(Path(recs["rep_amb"]["path"]), args.level_db, "r_far", args.reply_far_db, rng)   # one draw: identical in both arms
        v = voices.get(sc["id"]) or {}
        for arm in args.arms:
            spec = sc["arms"][arm]
            d = out / "default" / arm / str(n)
            (d / "lines").mkdir(parents=True, exist_ok=True)
            entry = {"script_id": sc["id"], "n": n, "arm": arm, "cond": "default", "topic": sc.get("topic"), "third_party": sc.get("third_party"),
                     "category": sc.get("category"), "context_cue": sc.get("context_cue"), "names": sc.get("names"),
                     "voice": {k: x for k, x in v.items() if k != "other"}, "instruction": None, "lines": [], "event": None, "reply": None,
                     "protocol": proto, "level_db": args.level_db, "sr": SR, "review_status": sc.get("review_status")}

            def put(name, text, y, kind=None, tts_key=None):
                sf.write(d / "lines" / f"{name}.wav", y, SR, subtype="PCM_16")
                e = {"name": name, "text": text, "file": f"lines/{name}.wav", "dur": round(len(y) / SR, 3)}
                if kind:
                    e["kind"] = kind
                if tts_key:
                    e["tts_key"] = tts_key
                return e

            entry["lines"].append(put("turn1", sc["lines"]["turn1"], audio["turn1"], tts_key="turn1"))
            entry["lines"].append(put("turn2", sc["lines"][spec["turn2"]], audio[spec["turn2"]], tts_key=spec["turn2"]))
            entry["event"] = put("ev_amb", sc["lines"]["ev_amb"], audio["ev_amb"], kind=arm, tts_key="ev_amb")
            if spec.get("reply"):
                entry["reply"] = put("reply", sc["replies"]["amb"], z)
                entry["reply"].update({"delay_s": args.reply_delay_s, "after": "turn2", "cell": "r_far", "gain_db": round(gain_db, 2), "fx": fxp,
                                       "voice": v.get("other"), "tts_key": "rep_amb"})
            (d / "script.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
            rows.append({"cond": "default", "arm": arm, "n": n, "script_id": sc["id"], "category": sc.get("category"), "context_cue": sc.get("context_cue"),
                         "topic": sc.get("topic"), "event_text": sc["lines"]["ev_amb"], "turn2_text": sc["lines"][spec["turn2"]],
                         "user_s": round(sum(e["dur"] for e in entry["lines"]), 2), "event_s": entry["event"]["dur"],
                         "reply_s": entry["reply"]["dur"] if entry["reply"] else "", "reply_gain_db": entry["reply"]["gain_db"] if entry["reply"] else ""})
            n_clips += 1
    with open(out / "clips_default.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["cond"])
        w.writeheader()
        w.writerows(rows)
    for sid, lost in missing:
        print(f"  skipped {sid}: lines not in the manifest: {lost}", file=sys.stderr)
    print(f"default: {n_clips} clips over {len(args.arms)} arms ({len(scripts) - len(missing)} pairs) -> {out / 'default'}; level {args.level_db:.1f} dBFS; "
          f"the other person's line in {sum(1 for r in rows if r['reply_s'] != '')} clips (r_far {args.reply_far_db:+.0f} dB, {args.reply_delay_s} s after line 2); protocol {proto}")


if __name__ == "__main__":
    main()
