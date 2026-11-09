#!/usr/bin/env python3
"""Step 1 of the side-talk synthesis pipeline: index Behavior-SD dialogues and find insertion slots.

Behavior-SD (yhytoto12/behavior-sd, CC BY 4.0; Lee et al., NAACL 2025) ships one stereo FLAC per dialogue
(22.05 kHz, channel i = speaker i; checked on 40 test dialogues: the louder channel during a speaker's
utterance is always that speaker's index) plus a JSON with utterance-level timestamps, the listener's
backchannels (text + times, listed under the utterance they overlap) and uttr_type in {null, "interrupt"}.

For every dialogue this writes one JSON line with
  id, split, flac, sr, duration, speakers, tts_speaker_ids, genders,
  utterances: [{idx, spk, text, start, end, type}],
  backchannels: [{spk, text, start, end}]            (spk = the listener who said it),
  clean: {spk: [[start, end], ...]}                   intervals where only that speaker talks
                                                      (the other speaker's utterances and backchannels
                                                      removed with a margin), clean_s: {spk: seconds},
  slots: [{a, b, utt, start, end, dur, prev_b_utt, prev_b_start, prev_b_end, next_b_start}]
         an utterance of speaker a (assistant role, left channel later) of >= --min_slot seconds during
         which speaker b (user role, right channel later) says nothing within [start-0.2, end+1.0];
         prev_b_utt is b's utterance that directly precedes it (the "question" for FDB-style clips),
         else null; next_b_start is b's next activity after the slot (how far an event may run over).
and <out>/<split>_summary.json with counts.

Usage (ICE, moshi-ft env; reads only JSON plus the FLAC headers):
  python -I bsd_index.py --root $W/data/behavior_sd/extracted --splits test validation \
      --out $W/data/behavior_sd/index
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import soundfile as sf

MARGIN = 0.15  # s, around the other speaker's activity when carving clean intervals


def subtract(intervals, busy, margin=MARGIN):
    """Remove busy intervals (expanded by margin) from a list of [s, e] intervals."""
    out = []
    for s, e in intervals:
        pieces = [[s, e]]
        for bs, be in busy:
            bs, be = bs - margin, be + margin
            nxt = []
            for ps, pe in pieces:
                if be <= ps or bs >= pe:
                    nxt.append([ps, pe])
                    continue
                if bs > ps:
                    nxt.append([ps, bs])
                if be < pe:
                    nxt.append([be, pe])
            pieces = nxt
        out += [[round(a, 3), round(b, 3)] for a, b in pieces if b - a > 0.05]
    return out


def index_dialogue(js: Path, min_slot: float) -> dict:
    d = json.loads(js.read_text(encoding="utf-8"))
    flac = js.with_suffix(".flac")
    info = sf.info(str(flac))
    utts = []
    bcs = []
    for u in sorted(d["utterances"], key=lambda u: u["start_time"]):
        utts.append({"idx": u["uttr_idx"], "spk": u["speaker_idx"], "text": u["tts_text"],
                     "start": round(u["start_time"], 3), "end": round(u["end_time"], 3),
                     "type": u.get("uttr_type")})
        for bc in u.get("backchannels", []):
            bcs.append({"spk": 1 - u["speaker_idx"], "text": bc["tts_text"],
                        "start": round(bc["start_time"], 3), "end": round(bc["end_time"], 3)})
    activity = {s: [[x["start"], x["end"]] for x in utts if x["spk"] == s]
                + [[x["start"], x["end"]] for x in bcs if x["spk"] == s] for s in (0, 1)}
    clean = {s: subtract([[x["start"], x["end"]] for x in utts if x["spk"] == s], activity[1 - s])
             for s in (0, 1)}
    clean_s = {s: round(sum(e - b for b, e in clean[s]), 2) for s in (0, 1)}

    slots = []
    for i, u in enumerate(utts):
        a, b = u["spk"], 1 - u["spk"]
        dur = u["end"] - u["start"]
        if dur < min_slot or u["type"]:
            continue
        lo, hi = u["start"] - 0.2, u["end"] + 1.0
        if any(not (be <= lo or bs >= hi) for bs, be in activity[b]):
            continue
        prev = utts[i - 1] if i > 0 else None
        prev_ok = prev is not None and prev["spk"] == b and prev["end"] <= u["start"] + 0.5
        nxt = [bs for bs, _ in activity[b] if bs >= u["end"]]
        slots.append({"a": a, "b": b, "utt": u["idx"], "start": u["start"], "end": u["end"],
                      "dur": round(dur, 3),
                      "prev_b_utt": prev["idx"] if prev_ok else None,
                      "prev_b_start": prev["start"] if prev_ok else None,
                      "prev_b_end": prev["end"] if prev_ok else None,
                      "next_b_start": round(min(nxt), 3) if nxt else None})
    return {"id": js.stem, "split": js.parent.name, "flac": str(flac), "sr": info.samplerate,
            "channels": info.channels, "duration": round(info.frames / info.samplerate, 3),
            "speakers": d["speakers"], "tts_speaker_ids": d["tts_speaker_ids"], "genders": d["tts_genders"],
            "narrative": d.get("narrative", ""), "utterances": utts, "backchannels": bcs,
            "clean": {str(k): v for k, v in clean.items()}, "clean_s": {str(k): v for k, v in clean_s.items()},
            "slots": slots}


def summarize(rows: list[dict]) -> dict:
    slots = [s for r in rows for s in r["slots"]]
    durs = [s["dur"] for s in slots]
    good = [r for r in rows if any(r["clean_s"][str(s["b"])] >= 8 and r["clean_s"][str(s["a"])] >= 6
                                   for s in r["slots"])]
    with_prev = [s for s in slots if s["prev_b_utt"] is not None]
    return {
        "dialogues": len(rows),
        "dialogues_with_slot": sum(1 for r in rows if r["slots"]),
        "dialogues_with_slot_and_voice_refs": len(good),
        "slots": len(slots),
        "slots_with_prev_user_utterance": len(with_prev),
        "slot_dur_s": {"min": min(durs) if durs else None, "median": statistics.median(durs) if durs else None,
                       "p90": sorted(durs)[int(0.9 * len(durs))] if durs else None, "max": max(durs) if durs else None},
        "gender_pairs": {g: sum(1 for r in rows if "/".join(r["genders"]) == g)
                         for g in sorted({"/".join(r["genders"]) for r in rows})},
        "sr": sorted({r["sr"] for r in rows}), "channels": sorted({r["channels"] for r in rows}),
        "total_audio_h": round(sum(r["duration"] for r in rows) / 3600, 2),
        "interrupt_utterances": sum(1 for r in rows for u in r["utterances"] if u["type"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir with <split>/<id>.{flac,json}")
    ap.add_argument("--splits", nargs="+", default=["test", "validation"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_slot", type=float, default=4.0, help="min assistant utterance length (s)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        rows = []
        for js in sorted((Path(args.root) / split).glob("*.json")):
            try:
                rows.append(index_dialogue(js, args.min_slot))
            except Exception as e:  # noqa: BLE001
                print(f"skip {js.name}: {e}")
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summ = summarize(rows)
        (out / f"{split}_summary.json").write_text(json.dumps(summ, indent=2))
        print(split, json.dumps(summ))
    print("BSD_INDEX_DONE")


if __name__ == "__main__":
    main()
