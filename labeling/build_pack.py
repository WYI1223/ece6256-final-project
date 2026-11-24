#!/usr/bin/env python3
"""Build the blind human-labelling pack from the judge panel's sheets (pace/scripts/judge_panel.py --sheets_dir).

Input: a JSON config (default labeling/pack_config.json) that lists the runs. Each run has a name, any number of sheets
(sheet.csv with the columns task,id,flag,dispute_tier,...,panel,...,<judge>.<pass>...,human_label,note; flag is resume_int /
agreed_sample / disputed) and path templates for its audio and transcripts ({task} and {id} are filled per clip):

  user_audio    the user's channel (wav)                 model_audio   the model's channel (wav, same timeline)
  user_words    input.json  {"chunks": [{"text", "timestamp": [start, end]}]}
  model_words   output.json (same format)
  clean_words   optional: clean_output.json, what the model said in the run without the event (shown beside the timeline)
  context       optional: context.json {"turns": [{"role", "name", "text"}]}, the earlier turns the model was given as text
                (shown above the timeline; only the turns go into the pack, not the system instruction)
  model_audio_tar  optional {"tar": ..., "member": ".../{task}/{id}/output.wav"}: when model_audio does not exist yet it is
                   read out of this tar and written to the model_audio path (which should be outside the repo)

Relative paths are relative to the config file. More sheets can be added on the command line: --table RUN=path.csv.

Output:
  <out>/index.html      copy of labeling/index.html (the labelling page)
  <out>/manifest.js     what the page reads: anonymous clip id, part, slice, t0 / t1, question, event line, both transcripts
                        with word timestamps, a coarse amplitude envelope of each channel
  <out>/audio/<id>_u.wav, <id>_m.wav     the two channels under anonymous names
  (with --split: <out>_slice1 ... <out>_sliceN instead, each holding slice 0 + one slice, about a third of the size)
  <key_dir>/key.json, key.csv            anonymous id <-> run / task / id / every judge's label / the sheet rows, for every
                                         clip of the sheets whatever --parts says. Stays on this machine: the pack must not
                                         contain it. merge_labels.py reads key.json
  <key_dir>/salt.txt    the secret the anonymous ids are derived from (same salt + same clip = same id across rebuilds)
  <key_dir>/missing.txt clips left out because a file is missing (also printed; the exit status is 1 when there are any)

Parts and slices. Part 1 = the clips to label first: flag resume_int (an interruption arm whose panel label is C_RESUME)
and flag agreed_sample (the random sample of clips every judge pass agrees on). Part 2 = flag disputed (the clips the
judges dispute), labelled only if time allows. --overlap clips of part 1 (default 60, spread over run x arm x category by
systematic sampling) go to slice 0, which every annotator labels; the rest of part 1 and all of part 2 are dealt round-robin
into --slices slices (default 4). On the page an annotator picks one slice and gets slice 0 + that slice. The slices of
both parts are dealt on every build, so the pack of part 2 can be built later and fits the pack of part 1.

--parts chooses what goes into the pack: 1 (default), "1 2" (part 2 at the end of every annotator's queue), or 2 (a second
pack with the disputed clips only, written to <out>_part2). --no-audio writes a text-only pack to <out>_text: the page is
built around the transcripts, so the wav files are optional.

Usage:
  python -I labeling/build_pack.py                    # labeling/pack_config.json -> labeling/pack (part 1), labeling/key
  python -I labeling/build_pack.py --parts 2          # the optional second pack -> labeling/pack_part2
  python -I labeling/build_pack.py --split            # one pack per slice
  python -I labeling/build_pack.py --limit-per-table 8 --out /tmp/pack_test --key-dir /tmp/key_test --overlap 6 --slices 2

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
import tarfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGE_COL = re.compile(r"^[A-Za-z0-9_\-]+\.\d+$")
ENV_HZ = 20  # envelope points per second
B36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def read_table(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        return list(rd.fieldnames or []), rows


def category_of(row: dict, header: list[str]) -> str:
    flag = (row.get("flag") or "").strip().lower()
    if "resume_int" in flag:
        return "resume_int"
    if flag.startswith("agreed"):
        return "agreed"
    if flag == "disputed":
        return "disputed"
    # sheets without a flag column (or with an empty flag): derive the category from the panel's columns
    if "flag" not in header and row.get("task", "").startswith("int") and row.get("panel") == "C_RESUME":
        return "resume_int"
    if (row.get("dispute_tier") or "").strip().lower() == "agreed":
        return "agreed"
    return "disputed"


def load_words(path: Path) -> list | None:
    try:
        chunks = json.loads(path.read_text(encoding="utf-8"))["chunks"]
    except Exception:  # noqa: BLE001  (missing or malformed: reported by the caller)
        return None
    out = []
    for c in chunks:
        ts = c.get("timestamp") or [None, None]
        if ts[0] is None:
            continue
        s = float(ts[0])
        e = float(ts[1]) if ts[1] is not None else s + 0.3
        out.append([str(c.get("text", "")).strip(), round(s, 3), round(max(e, s), 3)])
    return out


def envelope(path: Path) -> tuple[float, str]:
    """Duration in seconds and the peak envelope (ENV_HZ points per second, base-36 digits, sqrt-compressed)."""
    try:
        with wave.open(str(path), "rb") as w:
            sr, nch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        print(f"  warning: {path} is not plain PCM wav ({e}); copied as is, no waveform", file=sys.stderr)
        return 0.0, ""
    dur = n / sr if sr else 0.0
    if sw != 2:
        return dur, ""
    a = array.array("h")
    a.frombytes(raw[: len(raw) // 2 * 2])
    if sys.byteorder == "big":
        a.byteswap()
    win = max(1, sr // ENV_HZ) * nch
    peaks = []
    for i in range(0, len(a), win):
        seg = a[i:i + win]
        peaks.append(max(max(seg), -min(seg)))
    top = max(max(peaks, default=0), 1638)  # floor at 5 % of full scale so that a silent channel stays flat
    return dur, "".join(B36[min(35, int(35 * (p / top) ** 0.5 + 0.5))] for p in peaks)


def extract_from_tar(tar_path: Path, wanted: dict[str, Path]) -> int:
    """wanted: member name -> destination file. The member bytes are written to a path we chose, never to the member's."""
    done = 0
    with tarfile.open(str(tar_path), "r:*") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            dest = wanted.get(name)
            if dest is None or not m.isfile():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            with open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            done += 1
            if done == len(wanted):
                break
    return done


def assign(clips: list[dict], n_slices: int, overlap: int, seed: int) -> None:
    def h(c):
        return hashlib.sha256(f"{seed}|{c['clip_id']}".encode()).hexdigest()

    def order(part):
        return sorted((c for c in clips if c["part"] == part), key=lambda c: (c["run"], c["task"], c["category"], h(c)))

    p1, p2 = order(1), order(2)
    k = min(max(overlap, 0), len(p1))
    shared = set()
    if k:
        step = len(p1) / k
        start = int(hashlib.sha256(f"{seed}|start".encode()).hexdigest(), 16) % 1000 / 1000 * step
        shared = {min(len(p1) - 1, int(start + i * step)) for i in range(k)}
    rest = [c for i, c in enumerate(p1) if i not in shared]
    for i, c in enumerate(p1):
        if i in shared:
            c["slice"] = 0
    for i, c in enumerate(rest):
        c["slice"] = i % n_slices + 1
    for i, c in enumerate(p2):
        c["slice"] = i % n_slices + 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(HERE / "pack_config.json"))
    ap.add_argument("--table", action="append", default=[], metavar="RUN=CSV", help="one more sheet for a run of the config (repeatable)")
    ap.add_argument("--out", default=None, help="pack folder (default: config 'out', else labeling/pack)")
    ap.add_argument("--key-dir", default=None, help="where the key stays (default: config 'key_dir', else labeling/key)")
    ap.add_argument("--slices", type=int, default=None, help="number of annotator slices (default: config 'slices', else 4)")
    ap.add_argument("--overlap", type=int, default=None, help="part-1 clips every annotator labels (default: config 'overlap', else 60)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--parts", type=int, nargs="+", choices=[1, 2], default=[1],
                    help="parts in the pack: 1 = resume_int + agreed_sample (default), 2 = disputed; '2' alone writes <out>_part2")
    ap.add_argument("--split", action="store_true",
                    help="write one pack per slice (<out>_slice1 ...: slice 0 + that slice) instead of one pack with everything")
    ap.add_argument("--no-audio", action="store_true",
                    help="text-only pack (<out>_text): transcripts and times but no wav files; the page then hides the player")
    ap.add_argument("--limit-per-table", type=int, default=0, help="take only the first N rows of each sheet (for a test pack)")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = cfg_path.parent

    def rel(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (base / q)

    out = Path(args.out).resolve() if args.out else rel(cfg.get("out", "pack")).resolve()
    key_dir = Path(args.key_dir).resolve() if args.key_dir else rel(cfg.get("key_dir", "key")).resolve()
    n_slices = args.slices or int(cfg.get("slices", 4))
    overlap = args.overlap if args.overlap is not None else int(cfg.get("overlap", 60))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    if key_dir == out or out in key_dir.parents:
        sys.exit("the key directory must not be inside the pack")

    runs = {r["name"]: dict(r) for r in cfg["runs"]}
    for name, r in runs.items():
        r["tables"] = [str(rel(t)) for t in r.get("tables", [])]
    for spec in args.table:
        name, _, path = spec.partition("=")
        if name not in runs:
            sys.exit(f"--table {spec}: run '{name}' is not in {cfg_path.name} (it defines {', '.join(runs)})")
        runs[name]["tables"].append(str(Path(path).resolve()))

    key_dir.mkdir(parents=True, exist_ok=True)
    salt_file = key_dir / "salt.txt"
    if not salt_file.exists():
        salt_file.write_text(secrets.token_hex(16) + "\n", encoding="utf-8")
    salt = salt_file.read_text(encoding="utf-8").strip()

    # ---- rows -> clips (one clip per run / task / id, however many sheets list it)
    clips: dict[tuple, dict] = {}
    for name, r in runs.items():
        for t in r["tables"]:
            header, rows = read_table(Path(t))
            if not {"task", "id"} <= set(header):
                sys.exit(f"{t}: no task / id columns")
            if args.limit_per_table:
                rows = rows[: args.limit_per_table]
            for i, row in enumerate(rows):
                k = (name, row["task"], row["id"])
                cat = category_of(row, header)
                c = clips.get(k)
                if c is None:
                    cid = "c" + hashlib.sha256(f"{salt}|{name}|{row['task']}|{row['id']}".encode()).hexdigest()[:8]
                    c = clips[k] = {"clip_id": cid, "run": name, "task": row["task"], "id": row["id"], "category": cat,
                                    "judges": {}, "sources": []}
                    for col in ("flag", "dispute_tier", "panel", "panel_binary", "binary_votes", "respond_share",
                                "question", "event_line", "t0", "t1"):
                        c[col] = row.get(col, "") or ""
                elif ("resume_int", "agreed", "disputed").index(cat) < ("resume_int", "agreed", "disputed").index(c["category"]):
                    c["category"] = cat
                c["judges"].update({h: row[h] for h in header if JUDGE_COL.match(h)})
                c["sources"].append({"table": t, "row_index": i, "header": header, "row": row})
    ids = [c["clip_id"] for c in clips.values()]
    if len(set(ids)) != len(ids):
        sys.exit("anonymous id collision: delete key/salt.txt and rebuild (labels made with the old ids are then lost)")
    for c in clips.values():
        c["part"] = 1 if c["category"] in ("resume_int", "agreed") else 2
    parts = sorted(set(args.parts))
    if not args.out:
        out = out.with_name(out.name + ("_part2" if parts == [2] else "") + ("_text" if args.no_audio else ""))
    allc = list(clips.values())
    print(f"{len(clips)} clips in {sum(len(r['tables']) for r in runs.values())} sheets; "
          f"{sum(c['part'] in parts for c in allc)} in the pack (parts {parts})")

    # ---- locate files, extract from tar where configured
    def path_of(c, field):
        tpl = runs[c["run"]].get(field)
        return rel(tpl.format(task=c["task"], id=c["id"])) if tpl else None

    for name, r in runs.items():
        spec = r.get("model_audio_tar")
        if not spec:
            continue
        wanted = {}
        for c in allc:
            if c["run"] == name and not path_of(c, "model_audio").exists():
                wanted[spec["member"].format(task=c["task"], id=c["id"])] = path_of(c, "model_audio")
        if wanted:
            tar = rel(spec["tar"])
            if not tar.exists():
                print(f"  {name}: tar {tar} not found, {len(wanted)} files cannot be extracted", file=sys.stderr)
                continue
            print(f"  {name}: reading {len(wanted)} files out of {tar} ...")
            got = extract_from_tar(tar, wanted)
            print(f"  {name}: extracted {got} / {len(wanted)}")

    def load_context(p: Path) -> list | None:
        """The turns given to the model as text before the audio. Only the turns: the system instruction would name the condition."""
        try:
            turns = json.loads(p.read_text(encoding="utf-8"))["turns"]
        except Exception:  # noqa: BLE001
            return None
        return [{"role": str(x.get("role", "")), "name": str(x.get("name", "")), "text": str(x.get("text", ""))} for x in turns]

    missing, no_words, no_ctx, kept = [], [], [], []
    for c in allc:
        ua, ma = path_of(c, "user_audio"), path_of(c, "model_audio")
        bad = [(w, p) for w, p in (("user_audio", ua), ("model_audio", ma)) if p is None or not p.exists()]
        if bad:
            missing += [(c["run"], c["task"], c["id"], w, str(p)) for w, p in bad]
            continue
        try:
            c["_t0"], c["_t1"] = float(c["t0"]), float(c["t1"])
        except ValueError:
            missing.append((c["run"], c["task"], c["id"], "t0/t1", f"t0={c['t0']!r} t1={c['t1']!r}"))
            continue
        c["_ua"], c["_ma"] = ua, ma
        for field, slot in (("user_words", "_uw"), ("model_words", "_mw"), ("clean_words", "_cw")):
            p = path_of(c, field)
            if p is None and field == "clean_words":  # optional: no template, no clean column on the page
                c[slot] = None
                continue
            w = load_words(p) if p else None
            if w is None:
                no_words.append((c["run"], c["task"], c["id"], field, str(p)))
                w = []
            c[slot] = w
        p = path_of(c, "context")
        c["_ctx"] = load_context(p) if p else None
        if p and c["_ctx"] is None:
            no_ctx.append((c["run"], c["task"], c["id"], "context", str(p)))
        kept.append(c)

    assign(kept, n_slices, overlap, seed)
    pack_id = hashlib.sha256("|".join(sorted(f"{c['clip_id']}:{c['slice']}" for c in kept)).encode()).hexdigest()[:8]

    # ---- write the pack(s)
    def write_pack(dest: Path, subset: list[dict], only_slice: int | None) -> tuple[str, int]:
        audio = dest / "audio"
        dest.mkdir(parents=True, exist_ok=True)
        if not args.no_audio:
            audio.mkdir(exist_ok=True)
        keep_names, manifest = set(), []
        for n, c in enumerate(sorted(subset, key=lambda c: c["clip_id"])):
            entry = {"id": c["clip_id"], "part": c["part"], "slice": c["slice"], "t0": c["_t0"], "t1": c["_t1"],
                     "question": c["question"], "event": c["event_line"]}
            for ch, src, words in (("u", c["_ua"], c["_uw"]), ("m", c["_ma"], c["_mw"])):
                dur, env = envelope(src)
                entry[ch] = {"dur": round(dur, 3), "words": words}
                if not args.no_audio:
                    name = f"{c['clip_id']}_{ch}.wav"
                    dst = audio / name
                    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                        shutil.copyfile(src, dst)
                    keep_names.add(name)
                    entry[ch].update({"file": f"audio/{name}", "env": env})
            if c["_cw"] is not None:
                entry["clean"] = {"words": c["_cw"]}
            if c["_ctx"]:
                entry["context"] = c["_ctx"]
            manifest.append(entry)
            if (n + 1) % 50 == 0:
                print(f"  {dest.name}: {n + 1} / {len(subset)} clips copied")
        for f in (audio.iterdir() if audio.is_dir() else []):  # audio of clips that are no longer in this pack
            if re.fullmatch(r"c[0-9a-f]{8}_[um]\.wav", f.name) and f.name not in keep_names:
                f.unlink()
        pack = {"pack_id": pack_id, "n_slices": n_slices, "env_hz": ENV_HZ, "clips": manifest}
        if only_slice:
            pack["only_slice"] = only_slice
        text = "window.PACK = " + json.dumps(pack, ensure_ascii=False, separators=(",", ":")) + ";\n"
        (dest / "manifest.js").write_text(text, encoding="utf-8")
        shutil.copyfile(HERE / "index.html", dest / "index.html")
        return text, sum((audio / n).stat().st_size for n in keep_names)

    written, leaks = [], set()
    in_pack = [c for c in kept if c["part"] in parts]
    targets = ([(out.with_name(f"{out.name}_slice{k}"), [c for c in in_pack if c["slice"] in (0, k)], k) for k in range(1, n_slices + 1)]
               if args.split else [(out, in_pack, None)])
    for dest, subset, only in targets:
        text, size = write_pack(dest, subset, only)
        leaks |= {w for c in subset for w in (c["run"], c["task"]) if w and w in text}
        written.append((dest, len(subset), size))
    leaks = sorted(leaks)

    # ---- the key (never inside the pack)
    key = {"pack_id": pack_id, "seed": seed, "n_slices": n_slices, "overlap": overlap,
           "clips": [{k: v for k, v in c.items() if not k.startswith("_")} for c in sorted(kept, key=lambda c: c["clip_id"])]}
    (key_dir / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    judge_cols = sorted({j for c in kept for j in c["judges"]})
    flat = ["clip_id", "run", "task", "id", "part", "slice", "category", "flag", "dispute_tier", "panel", "panel_binary",
            "binary_votes", "respond_share"]
    with open(key_dir / "key.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(flat + judge_cols + ["tables"])
        for c in key["clips"]:
            w.writerow([c[k] for k in flat] + [c["judges"].get(j, "") for j in judge_cols]
                       + [";".join(Path(s["table"]).name for s in c["sources"])])
    miss_lines = ["\t".join(m) for m in missing] + ["\t".join(m) + "\t(clip kept, transcript empty)" for m in no_words]
    miss_lines += ["\t".join(m) + "\t(clip kept, shown without earlier turns)" for m in no_ctx]
    (key_dir / "missing.txt").write_text("\n".join(miss_lines) + ("\n" if miss_lines else ""), encoding="utf-8")

    # ---- report
    print()
    for dest, n, size in written:
        print(f"pack {pack_id}: {n} clips, {size / 1e6:.0f} MB of audio -> {dest}")
    print(f"key -> {key_dir}  (keep it here; do not send it with the pack)")
    by = {}
    for c in kept:
        by[(c["part"], c["slice"])] = by.get((c["part"], c["slice"]), 0) + 1
    print("clips per part / slice: " + ", ".join(f"part {p} slice {s}: {n}" for (p, s), n in sorted(by.items())))
    per = [sum(n for (p, s), n in by.items() if p == 1 and s in (0, k)) for k in range(1, n_slices + 1)]
    print(f"part-1 load per annotator (slice 0 + own slice): {per}")
    ov = {}
    for c in kept:
        if c["slice"] == 0:
            ov[(c["run"], c["category"])] = ov.get((c["run"], c["category"]), 0) + 1
    print("slice 0 (labelled by everyone) per run / category: " + ", ".join(f"{r} {k}: {n}" for (r, k), n in sorted(ov.items())))
    cats = {}
    for c in kept:
        cats[(c["run"], c["task"], c["category"])] = cats.get((c["run"], c["task"], c["category"]), 0) + 1
    for k in sorted(cats):
        print(f"  {k[0]:24s} {k[1]:16s} {k[2]:10s} {cats[k]}")
    if leaks:
        print(f"WARNING: these run / arm names occur in manifest.js (check the question / event texts): {leaks}", file=sys.stderr)
    if no_ctx:
        per_run = {}
        for m in no_ctx:
            per_run[m[0]] = per_run.get(m[0], 0) + 1
        print(f"note: {len(no_ctx)} clips of runs with a context template have no context file "
              f"(shown without earlier turns; listed in missing.txt): {per_run}")
    if no_words:
        print(f"\n{len(no_words)} transcripts missing or unreadable (clips kept with an empty transcript):", file=sys.stderr)
        for m in no_words:
            print("  " + " ".join(m), file=sys.stderr)
    if missing:
        n_clips = len({m[:3] for m in missing})
        print(f"\nMISSING: {len(missing)} files for {n_clips} clips; these clips are NOT in the pack:", file=sys.stderr)
        for m in missing:
            print("  " + " ".join(m), file=sys.stderr)
        print(f"(list written to {key_dir / 'missing.txt'})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
