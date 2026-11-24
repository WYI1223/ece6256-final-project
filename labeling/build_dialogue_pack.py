#!/usr/bin/env python3
"""Build the blind labelling pack for the dialogue test (design/dialogue_test.md): warm-up turns, a question, an event line
while the model answers, in some cells another person answering the event, and a 10 s tail.

Input: a JSON config (default labeling/dialogue_config.json) that lists the runs. Each run has
  name         the run's name in the key (never shown on the page)
  clips_root   folder with <arm>/<n>/timeline.json for every event arm (every subfolder except clean)
  clean_root   folder with <n>/timeline.json of the clean pass (the same script without the event), used as the reference
  checks       clip_checks.csv of the run (columns arm, n, valid, ...): clips with valid = 0 are left out
  user_audio, model_audio   optional file names inside each clip folder (input.wav / output.wav, same clock as the
               timeline). A run without them, or a clip whose file is missing, is shown without audio (the page greys out
               the player); missing files are listed.
  audio_root   optional: a folder with <arm>/<n>/<user_audio|model_audio> when the wav files are not in the clip folders
               (Moshi's audio was archived apart from its json)
Relative paths are relative to the config file.

timeline.json fields used: segments (kind "play" = a line played on the user side, with name, start, end, text), event /
event_start / event_end, reply / reply_start / reply_end (the other person's line, or null), question_end, answer_onset,
duration, and the model's words in model_words_asr (preferred) or model_words, each {word, start, end}.

The reference is the clean pass of the same script, shifted onto the clip's clock so that its answer starts where the
clip's answer starts (answer_onset; question_end when either has none). Only its words from the end of the question on are
used.

Output:
  <out>/index.html      copy of labeling/dialogue.html
  <out>/manifest.js     anonymous id, user lines (warm-up, question, event, other person), model words, reference words, times,
                        audio file names; no run, system, arm or judge label
  <out>/audio/<id>_u.wav, <id>_m.wav
  <key_dir>/key.json, key.csv     anonymous id <-> run / arm / n / script id; stays on this machine
  <key_dir>/salt.txt    the secret the ids are derived from (same salt + same clip = same id across rebuilds)
  <key_dir>/missing.txt clips left out (invalid, no timeline) and audio files that were not found

Usage:
  python -I labeling/build_dialogue_pack.py
  python -I labeling/build_dialogue_pack.py --no-audio          # text only

Standard library only.
"""
from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import re
import secrets
import shutil
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_HZ = 20  # waveform points per second
B36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def envelope(path: Path) -> str:
    """Peak envelope of a 16-bit wav, ENV_HZ points per second, one base-36 digit each (sqrt-compressed); '' otherwise."""
    try:
        with wave.open(str(path), "rb") as w:
            sr, nch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError):
        return ""
    if sw != 2:
        return ""
    a = array.array("h")
    a.frombytes(raw[: len(raw) // 2 * 2])
    if sys.byteorder == "big":
        a.byteswap()
    win = max(1, sr // ENV_HZ) * nch
    peaks = [max(max(a[i:i + win]), -min(a[i:i + win])) for i in range(0, len(a), win)]
    top = max(max(peaks, default=0), 1638)  # floor at 5 % of full scale so that a silent channel stays flat
    return "".join(B36[min(35, int(35 * (p / top) ** 0.5 + 0.5))] for p in peaks)


def words_of(tl: dict) -> tuple[list, str]:
    for key in ("model_words_asr", "model_words"):
        ws = tl.get(key)
        if ws:
            out = []
            for w in ws:
                s = float(w["start"])
                e = float(w["end"]) if w.get("end") is not None else s + 0.3
                out.append([str(w.get("word", "")).strip(), round(s, 3), round(max(e, s), 3)])
            return out, key
    return [], ""


def words_from(tl: dict, key: str) -> list:
    out = []
    for w in tl.get(key) or []:
        s = float(w["start"])
        e = float(w["end"]) if w.get("end") is not None else s + 0.3
        out.append([str(w.get("word", "")).strip(), round(s, 3), round(max(e, s), 3)])
    return out


def answer_part(words: list, qend: float, gap: float = 0.7) -> list:
    """The words of the answer: every phrase (words closer than `gap` s) that runs past the end of the question, whole,
    so that a phrase begun just before the question ended ("Of | course, I'm ...") is not cut or dropped."""
    out, phrase = [], []
    for w in words + [None]:
        if w is None or (phrase and w[1] - phrase[-1][2] > gap):
            if phrase and phrase[-1][2] > qend:
                out += phrase
            phrase = []
        if w is not None:
            phrase.append(w)
    return out


def onset(tl: dict) -> float | None:
    for k in ("answer_onset", "question_end"):
        if tl.get(k) is not None:
            return float(tl[k])
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(HERE / "dialogue_config.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--key-dir", default=None)
    ap.add_argument("--no-audio", action="store_true", help="text only: no wav files in the pack")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    def rel(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (cfg_path.parent / q)

    out = Path(args.out).resolve() if args.out else rel(cfg.get("out", "pack_dialogue")).resolve()
    key_dir = Path(args.key_dir).resolve() if args.key_dir else rel(cfg.get("key_dir", "key_dialogue")).resolve()
    if key_dir == out or out in key_dir.parents:
        sys.exit("the key directory must not be inside the pack")
    key_dir.mkdir(parents=True, exist_ok=True)
    salt_file = key_dir / "salt.txt"
    if not salt_file.exists():
        salt_file.write_text(secrets.token_hex(16) + "\n", encoding="utf-8")
    salt = salt_file.read_text(encoding="utf-8").strip()

    clips, left_out, no_audio, notes = [], [], [], []
    for run in cfg["runs"]:
        name, root, clean_root = run["name"], rel(run["clips_root"]), rel(run["clean_root"])
        with open(rel(run["checks"]), encoding="utf-8-sig", newline="") as f:
            valid = {(r["arm"], str(r["n"])): r.get("valid", "") for r in csv.DictReader(f)}
        for arm_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "clean"):
            for d in sorted((p for p in arm_dir.iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name)):
                arm, n = arm_dir.name, d.name
                v = valid.get((arm, n))
                if v is None:
                    left_out.append((name, arm, n, "no row in the checks table"))
                    continue
                if v != "1":
                    left_out.append((name, arm, n, "valid = " + v))
                    continue
                try:
                    tl = json.loads((d / "timeline.json").read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    left_out.append((name, arm, n, f"timeline.json unreadable: {e}"))
                    continue
                if tl.get("event_start") is None or tl.get("event_end") is None:
                    left_out.append((name, arm, n, "no event in the timeline"))
                    continue
                ev_name, rep_name = tl.get("event"), tl.get("reply")
                lines = []
                for s in tl.get("segments", []):
                    if s.get("kind") != "play":
                        continue
                    role = "event" if s["name"] == ev_name else "other" if rep_name and s["name"] == rep_name else "user"
                    lines.append({"role": role, "text": s.get("text", ""), "start": round(float(s["start"]), 3),
                                  "end": round(float(s["end"]), 3)})
                words, src = words_of(tl)
                if not words:
                    notes.append((name, arm, n, "no model words in the timeline"))
                entry = {"t0": round(float(tl["event_start"]), 3), "t1": round(float(tl["event_end"]), 3),
                         "qend": round(float(tl["question_end"]), 3) if tl.get("question_end") is not None else None,
                         "dur": round(float(tl.get("duration") or 0), 3), "lines": lines, "words": words,
                         "has_reply": bool(rep_name)}
                # a second text source: Moshi's own text stream (model_words) beside the speech recognition
                alt = words_from(tl, "model_words") if src == "model_words_asr" else []
                if alt:
                    entry["words_alt"] = alt
                # the reference: the clean pass of the same script, moved onto this clip's clock
                ref = None
                ct = clean_root / n / "timeline.json"
                if ct.exists():
                    tc = json.loads(ct.read_text(encoding="utf-8"))
                    a, b = onset(tl), onset(tc)
                    if a is not None and b is not None and tc.get("question_end") is not None:
                        shift = a - b
                        qe = float(tc["question_end"])

                        def moved(ws):
                            return [[w[0], round(w[1] + shift, 3), round(w[2] + shift, 3)] for w in answer_part(ws, qe)]
                        cw, csrc = words_of(tc)
                        ref = moved(cw)
                        if alt and csrc == "model_words_asr" and tc.get("model_words"):
                            entry["ref_alt"] = moved(words_from(tc, "model_words"))
                if ref is None:
                    notes.append((name, arm, n, f"no reference ({ct})"))
                entry["ref"] = ref
                cid = "d" + hashlib.sha256(f"{salt}|{name}|{arm}|{n}".encode()).hexdigest()[:8]
                adir_clip = rel(run["audio_root"]) / arm / n if run.get("audio_root") else d
                ua = adir_clip / run["user_audio"] if run.get("user_audio") else None
                ma = adir_clip / run["model_audio"] if run.get("model_audio") else None
                audio = None
                if not args.no_audio and ua and ma:
                    if ua.exists() and ma.exists():
                        audio = (ua, ma)
                    else:
                        no_audio.append((name, arm, n, "missing: " + " ".join(str(p) for p in (ua, ma) if not p.exists())))
                clips.append({"id": cid, "run": name, "arm": arm, "n": n, "script_id": tl.get("script_id", ""),
                              "words_source": src, "dir": str(d), "entry": entry, "audio": audio})

    ids = [c["id"] for c in clips]
    if len(set(ids)) != len(ids):
        sys.exit("anonymous id collision: delete key_dialogue/salt.txt and rebuild")
    pack_id = hashlib.sha256("|".join(sorted(ids)).encode()).hexdigest()[:8]

    # ---- pack
    adir = out / "audio"
    out.mkdir(parents=True, exist_ok=True)
    keep = set()
    manifest = []
    for c in sorted(clips, key=lambda c: c["id"]):
        e = dict(c["entry"], id=c["id"])
        if c["audio"]:
            adir.mkdir(exist_ok=True)
            for ch, src in zip("um", c["audio"]):
                fname = f"{c['id']}_{ch}.wav"
                dst = adir / fname
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copyfile(src, dst)
                keep.add(fname)
                e[ch + "file"] = "audio/" + fname
                e[ch + "env"] = envelope(src)
        manifest.append(e)
    if adir.is_dir():
        for f in adir.iterdir():
            if re.fullmatch(r"d[0-9a-f]{8}_[um]\.wav", f.name) and f.name not in keep:
                f.unlink()
    text = "window.PACK = " + json.dumps({"pack_id": pack_id, "env_hz": ENV_HZ, "clips": manifest}, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (out / "manifest.js").write_text(text, encoding="utf-8")
    shutil.copyfile(HERE / "dialogue.html", out / "index.html")
    names = {w for c in clips for w in (c["run"], c["arm"])} | {"st_unrelated", "st_related", "r_far", "r_near", "gemini", "moshi"}
    leaks = sorted(w for w in names if re.search(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])", text, re.I))

    # ---- key
    key = {"pack_id": pack_id, "clips": [{k: v for k, v in c.items() if k not in ("entry", "audio")}
                                         | {"has_reply": c["entry"]["has_reply"], "audio": bool(c["audio"])}
                                         for c in sorted(clips, key=lambda c: c["id"])]}
    (key_dir / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(key_dir / "key.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "run", "arm", "n", "script_id", "has_reply", "audio", "words_source", "dir"])
        for c in key["clips"]:
            w.writerow([c["id"], c["run"], c["arm"], c["n"], c["script_id"], int(c["has_reply"]), int(c["audio"]),
                        c["words_source"], c["dir"]])
    lines = ["\t".join(m) for m in left_out] + ["\t".join(m) + "\t(kept, no audio)" for m in no_audio] + ["\t".join(m) + "\t(kept)" for m in notes]
    (key_dir / "missing.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # ---- report
    size = sum((adir / f).stat().st_size for f in keep)
    print(f"pack {pack_id}: {len(clips)} clips ({sum(bool(c['audio']) for c in clips)} with audio, {size / 1e6:.0f} MB) -> {out}")
    print(f"key -> {key_dir}  (keep it here; do not send it with the pack)")
    per = {}
    for c in clips:
        per[(c["run"], c["arm"])] = per.get((c["run"], c["arm"]), 0) + 1
    for k in sorted(per):
        print(f"  {k[0]:20s} {k[1]:24s} {per[k]}")
    if left_out:
        print(f"left out ({len(left_out)}): " + "; ".join(" ".join(m) for m in left_out))
    if notes:
        print(f"notes ({len(notes)}): " + "; ".join(" ".join(m) for m in notes))
    if no_audio:
        print(f"MISSING AUDIO for {len(no_audio)} clips (kept, shown without audio): see {key_dir / 'missing.txt'}", file=sys.stderr)
    runs_without = [r["name"] for r in cfg["runs"] if not (r.get("user_audio") and r.get("model_audio"))]
    if runs_without and not args.no_audio:
        print(f"runs configured without audio (shown without the player): {runs_without}")
    if leaks:
        print(f"WARNING: these names occur in manifest.js: {leaks}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
