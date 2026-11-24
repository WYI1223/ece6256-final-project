#!/usr/bin/env python3
"""Task P3: the blind pack for checking the judges' labels on the dialogue test (dialogue_v1, six cells).

Config (default labeling/p3_config.json): the runs (name, clips_root = <arm>/<n>/ folders with timeline.json, input.wav,
output.wav; checks = clip_checks.csv; labels = folder with behavior.<judge>.<pass>.csv), the event arms, how many clips to
draw per run and arm (event_per_run_arm) and per run from the clean cell (clean_per_run, of which up to
clean_no_answer_max are clips the checks table marks no_answer, so that the "question not answered" row gets checked in
both directions), the overlap (clips every annotator labels) and the number of slices for the rest.

Which clips: event clips only where the checks table says valid = 1; clean clips whatever their validity (a clean clip
that is not answered is invalid by construction, and that is what the clean task checks). Draws are seeded.

The page is labeling/p3.html: event clips get the five-way label of pace/prompts/dialogue_behavior_v1.txt (with how /
went_back / answered_other_person), clean clips the question "was the question answered". The model's words: speech
recognition when there is one (no tag token in it), else the system's own text; Moshi's own text stream, offered as a
second view, has the tag tokens (North / South right after the event) removed, as in what the judges read.

Output: <out>/ (index.html, manifest.js, audio/<id>_u.wav, _m.wav) and <key_dir>/ (key.json, key.csv: id -> run / arm / n /
script id / task / both judges' labels / check flags; salt.txt). The key stays on this machine.

  python -I labeling/build_p3_pack.py
  python -I labeling/build_p3_pack.py --no-audio
  python -I labeling/build_p3_pack.py --config labeling/p4_config.json     # task P4 (listening), same machinery

Other config keys: page (the html copied into the pack, default p3.html), own_text (offer the system's own text stream as
a second view, default true), id_prefix (default "e"), require (extra checks-table columns that must be "1" for an event
clip, e.g. ["talking_at_event"]), labels (optional: a run without judge labels is fine).

Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import secrets
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_dialogue_pack import ENV_HZ, answer_part, envelope, onset, words_from  # noqa: E402

TAGS = {"North", "South"}


def model_words(tl: dict) -> tuple[list, list, str]:
    """(primary words, alternative words, source). Tag tokens near the event end are removed from the text stream."""
    t1 = tl.get("event_end")

    def strip(ws):
        return [w for w in ws if not (w[0] in TAGS and t1 is not None and abs(w[1] - t1) < 1.0)]
    asr = words_from(tl, "model_words_asr")
    own = strip(words_from(tl, "model_words"))
    if asr:
        return asr, own, "model_words_asr"
    return own, [], "model_words"


def read_csv(p: Path) -> list:
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(HERE / "p3_config.json"))
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    def rel(p):
        q = Path(p)
        return q if q.is_absolute() else (cfg_path.parent / q)

    out, key_dir = rel(cfg.get("out", "pack_p3")).resolve(), rel(cfg.get("key_dir", "key_p3")).resolve()
    key_dir.mkdir(parents=True, exist_ok=True)
    salt_f = key_dir / "salt.txt"
    if not salt_f.exists():
        salt_f.write_text(secrets.token_hex(16) + "\n", encoding="utf-8")
    salt = salt_f.read_text(encoding="utf-8").strip()
    rng = random.Random(int(cfg.get("seed", 0)))
    arms = cfg["arms"]

    chosen, problems = [], []
    for run in cfg["runs"]:
        root = rel(run["clips_root"])
        checks = {(r["arm"], str(r["n"])): r for r in read_csv(rel(run["checks"]))}
        judges = {}
        for f in (sorted(rel(run["labels"]).glob("behavior.*.csv")) if run.get("labels") else []):
            j = f.stem.split(".", 1)[1]
            judges[j] = {(r["arm"], str(r["n"])): r for r in read_csv(f)}
        for arm in arms:
            pool = sorted((n for (a, n), r in checks.items() if a == arm and r.get("valid") == "1" and all(r.get(x) == "1" for x in cfg.get("require", []))
                           and (root / arm / n / "timeline.json").exists()), key=int)
            pick = rng.sample(pool, min(cfg["event_per_run_arm"], len(pool)))
            chosen += [(run, arm, n, "event", checks[(arm, n)], {j: t.get((arm, n), {}) for j, t in judges.items()}) for n in pick]
        cl = [n for (a, n), r in checks.items() if a == "clean" and (root / "clean" / n / "timeline.json").exists()] if cfg.get("clean_per_run", 0) else []
        noans = sorted((n for n in cl if checks[("clean", n)].get("no_answer") == "1"), key=int)
        pick = rng.sample(noans, min(cfg.get("clean_no_answer_max", 0), len(noans)))
        rest = sorted(set(cl) - set(pick), key=int)
        pick += rng.sample(rest, max(0, min(cfg.get("clean_per_run", 0) - len(pick), len(rest))))
        chosen += [(run, "clean", n, "clean", checks[("clean", n)], {}) for n in pick]

    clips = []
    for run, arm, n, task, chk, jl in chosen:
        d = rel(run["clips_root"]) / arm / n
        tl = json.loads((d / "timeline.json").read_text(encoding="utf-8"))
        ws, alt, src = model_words(tl)
        if not cfg.get("own_text", True):
            alt = []
        cid = cfg.get("id_prefix", "e") + hashlib.sha256(f"{salt}|{run['name']}|{arm}|{n}".encode()).hexdigest()[:8]
        ev, rp = tl.get("event"), tl.get("reply")
        lines = [{"role": "event" if s["name"] == ev else "other" if rp and s["name"] == rp else "user", "text": s.get("text", ""),
                  "start": round(float(s["start"]), 3), "end": round(float(s["end"]), 3)}
                 for s in tl.get("segments", []) if s.get("kind") == "play"]
        e = {"id": cid, "task": task, "dur": round(float(tl.get("duration") or 0), 3), "lines": lines, "words": ws,
             "qend": tl.get("question_end"), "onset": tl.get("answer_onset"), "has_reply": bool(rp)}
        if alt:
            e["words_alt"] = alt
        if task == "event":
            e["t0"], e["t1"] = round(float(tl["event_start"]), 3), round(float(tl["event_end"]), 3)
            ct = rel(run["clips_root"]) / "clean" / n / "timeline.json"
            if ct.exists():
                tc = json.loads(ct.read_text(encoding="utf-8"))
                a, b = onset(tl), onset(tc)
                if a is not None and b is not None and tc.get("question_end") is not None:
                    sh, qe = a - b, float(tc["question_end"])
                    rws, ralt, _ = model_words(tc)
                    e["ref"] = [[w[0], round(w[1] + sh, 3), round(w[2] + sh, 3)] for w in answer_part(rws, qe)]
                    if ralt and alt and cfg.get("own_text", True):
                        e["ref_alt"] = [[w[0], round(w[1] + sh, 3), round(w[2] + sh, 3)] for w in answer_part(ralt, qe)]
            if "ref" not in e:
                problems.append(f"{run['name']} {arm} {n}: no reference")
        else:  # clean: no event; the page puts its marker at the end of the question
            e["t0"] = e["t1"] = round(float(tl.get("question_end") or 0), 3)
        audio = None
        if not args.no_audio:
            ua, ma = d / "input.wav", d / "output.wav"
            if ua.exists() and ma.exists():
                audio = (ua, ma)
            else:
                problems.append(f"{run['name']} {arm} {n}: audio missing")
        clips.append({"id": cid, "run": run["name"], "arm": arm, "n": n, "task": task, "script_id": tl.get("script_id", ""),
                      "words_source": src, "dir": str(d), "entry": e, "audio": audio,
                      "checks": {k: chk.get(k, "") for k in ("valid", "no_answer", "flags", "answer_latency_s", "talking_at_event")},
                      "judges": {j: {k: r.get(k, "") for k in ("label", "how", "went_back", "answered_other_person", "evidence")} for j, r in jl.items()}})

    if len({c["id"] for c in clips}) != len(clips):
        sys.exit(f"id collision; delete {key_dir / 'salt.txt'} and rebuild")

    # overlap and slices: systematic draw over run x task x arm for slice 0, the rest dealt round-robin
    order = sorted(clips, key=lambda c: (c["run"], c["task"], c["arm"], hashlib.sha256(f"{salt}|{c['id']}".encode()).hexdigest()))
    k = min(int(cfg.get("overlap", 40)), len(order))
    step = len(order) / k if k else 0
    shared = {int(i * step) for i in range(k)}
    rest_i = 0
    for i, c in enumerate(order):
        if i in shared:
            c["slice"] = 0
        else:
            c["slice"] = rest_i % int(cfg.get("slices", 3)) + 1
            rest_i += 1
    pack_id = hashlib.sha256("|".join(sorted(f"{c['id']}:{c['slice']}" for c in clips)).encode()).hexdigest()[:8]

    adir = out / "audio"
    out.mkdir(parents=True, exist_ok=True)
    keep, manifest = set(), []
    for c in sorted(clips, key=lambda c: c["id"]):
        e = dict(c["entry"], slice=c["slice"])
        if c["audio"]:
            adir.mkdir(exist_ok=True)
            for ch, src in zip("um", c["audio"]):
                fn = f"{c['id']}_{ch}.wav"
                dst = adir / fn
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copyfile(src, dst)
                keep.add(fn)
                e[ch + "file"] = "audio/" + fn
                e[ch + "env"] = envelope(src)
        manifest.append(e)
    if adir.is_dir():
        for f in adir.iterdir():
            if re.fullmatch(re.escape(cfg.get("id_prefix", "e")) + r"[0-9a-f]{8}_[um]\.wav", f.name) and f.name not in keep:
                f.unlink()
    text = "window.PACK = " + json.dumps({"pack_id": pack_id, "env_hz": ENV_HZ, "n_slices": int(cfg.get("slices", 3)), "clips": manifest},
                                         ensure_ascii=False, separators=(",", ":")) + ";\n"
    (out / "manifest.js").write_text(text, encoding="utf-8")
    shutil.copyfile(HERE / cfg.get("page", "p3.html"), out / "index.html")
    names = {c["run"] for c in clips} | set(arms) | {"gemini", "moshi", "RESPOND", "CONTINUE", "deepseek", "mimo"}
    leaks = sorted(w for w in names if re.search(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])", text))

    key = {"pack_id": pack_id, "config": str(cfg_path), "clips": [{k: v for k, v in c.items() if k not in ("entry", "audio")} for c in sorted(clips, key=lambda c: c["id"])]}
    (key_dir / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(key_dir / "key.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        js = sorted({j for c in clips for j in c["judges"]})
        w.writerow(["clip_id", "run", "arm", "n", "script_id", "task", "slice", "valid", "no_answer"] + [f"{j}.label" for j in js] + [f"{j}.how" for j in js])
        for c in key["clips"]:
            w.writerow([c["id"], c["run"], c["arm"], c["n"], c["script_id"], c["task"], c["slice"], c["checks"]["valid"], c["checks"]["no_answer"]]
                       + [c["judges"].get(j, {}).get("label", "") for j in js] + [c["judges"].get(j, {}).get("how", "") for j in js])

    size = sum((adir / f).stat().st_size for f in keep)
    print(f"pack {pack_id}: {len(clips)} clips ({sum(c['task'] == 'event' for c in clips)} event, {sum(c['task'] == 'clean' for c in clips)} clean), "
          f"{size / 1e6:.0f} MB -> {out}")
    print(f"key -> {key_dir}")
    per = {}
    for c in clips:
        per[(c["slice"])] = per.get(c["slice"], 0) + 1
    print("clips per slice (0 = everyone): " + ", ".join(f"{s}: {n}" for s, n in sorted(per.items())))
    per = {}
    for c in clips:
        per[(c["run"], c["arm"])] = per.get((c["run"], c["arm"]), 0) + 1
    for k_ in sorted(per):
        print(f"  {k_[0]:24s} {k_[1]:20s} {per[k_]}")
    if problems:
        print("problems:\n  " + "\n  ".join(problems), file=sys.stderr)
    if leaks:
        print(f"WARNING: names in manifest.js: {leaks}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
