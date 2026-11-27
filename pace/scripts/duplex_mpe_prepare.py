#!/usr/bin/env python3
"""Design 40.1 / 40.11: fetch the Duplex-MPE files for the committed 200-pair subset and lay out a dataset directory the
official runner (github step-out/Duplex-MPE, `python -m duplex_mpe run --data DIR`) reads as is.

Step `meta`  : the metadata files (dataset.json, both manifests, audio_inventory.json, README.md, LICENSE) at the pinned
               revision into OUT/meta/ (sha256 of the manifests checked against subset200.json).
Step `audio` : every file in subset200_audio.tsv (the 3,129 turn clips of the 400 streams + the duty preamble) into
               OUT/sub200/audio/..., sha256 and byte size checked against the tsv (which comes from audio_inventory.json);
               a file already present with the right sha256 is not fetched again.
Step `layout`: OUT/sub200/{dataset.json, manifests/explicit.json, manifests/implicit.json, audio_inventory.json} with the
               scene objects of the 200 pairs copied unchanged (only the list is shortened; inventory restricted to the
               files present); writes OUT/sub200/MD5SUMS (md5 of every file under sub200/) and prints counts and bytes.
Usage (ICE login node): python -I -B duplex_mpe_prepare.py --step meta|audio|layout --subset pace/results/duplex_mpe --out $W/data/duplex_mpe
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "ChengqianMa/Duplex-MPE"
META = ["dataset.json", "manifests/explicit.json", "manifests/implicit.json", "audio_inventory.json", "README.md", "LICENSE"]


def url(rev: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/{path}"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(u: str, dst: Path, tries: int = 4) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for k in range(tries):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
                n = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    fh.write(b)
                    n += len(b)
            tmp.replace(dst)
            return n
        except Exception as e:                      # noqa: BLE001
            if k == tries - 1:
                raise RuntimeError(f"{u}: {e}") from e
            time.sleep(3 * (k + 1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["meta", "audio", "layout"])
    ap.add_argument("--subset", required=True, help="dir with subset200.json / subset200_audio.tsv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="subset200", help="list name: <tag>.json / <tag>_audio.tsv (subset200 -> dir sub200; smoke1 -> dir smoke1)")
    a = ap.parse_args()
    sub = json.loads((Path(a.subset) / f"{a.tag}.json").read_text(encoding="utf-8"))
    rev = sub["source"]["revision"]
    out = Path(a.out)
    if a.step == "meta":
        for f in META:
            n = fetch(url(rev, f), out / "meta" / f)
            print(f"{f}: {n} bytes", flush=True)
        for side in ("explicit", "implicit"):
            got = sha256(out / "meta" / "manifests" / f"{side}.json")
            want = sub["source"]["manifest_sha256"][side]
            assert got == want, f"{side} manifest sha256 {got} != subset200.json {want}"
        print("manifest sha256 match subset200.json")
        return
    rows = [l.rstrip("\n").split("\t") for l in (Path(a.subset) / f"{a.tag}_audio.tsv").read_text(encoding="utf-8").splitlines() if l.strip()]
    root = out / ("sub200" if a.tag == "subset200" else a.tag)
    if a.step == "audio":
        def one(r):
            path, sh, nb = r[0], r[1], int(r[2])
            dst = root / path
            if dst.exists() and dst.stat().st_size == nb and sha256(dst) == sh:
                return 0, "kept"
            n = fetch(url(rev, path), dst)
            got = sha256(dst)
            if n != nb or got != sh:
                raise RuntimeError(f"{path}: {n} bytes sha {got}, want {nb} / {sh}")
            return n, "fetched"
        t0, tot, k = time.time(), 0, 0
        with ThreadPoolExecutor(a.workers) as ex:
            for n, _ in ex.map(one, rows):
                tot += n
                k += 1
                if k % 250 == 0:
                    print(f"{k}/{len(rows)} files, {tot / 1e6:.0f} MB fetched, {time.time() - t0:.0f} s", flush=True)
        print(f"audio done: {len(rows)} files checked (sha256 + bytes), {tot / 1e6:.1f} MB fetched in {time.time() - t0:.0f} s")
        return
    # layout
    pairs = set(sub["pairs"])
    meta = out / "meta"
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "dataset.json").write_bytes((meta / "dataset.json").read_bytes())
    for side in ("explicit", "implicit"):
        scenes = json.loads((meta / "manifests" / f"{side}.json").read_text(encoding="utf-8"))
        keep = [s for s in scenes if s["pair_id"] in pairs]
        assert len(keep) == len(pairs), (side, len(keep))
        (root / "manifests" / f"{side}.json").write_text(json.dumps(keep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    have = {r[0] for r in rows}
    inv = [x for x in json.loads((meta / "audio_inventory.json").read_text(encoding="utf-8")) if x["path"] in have]
    (root / "audio_inventory.json").write_text(json.dumps(inv, indent=1) + "\n", encoding="utf-8")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "MD5SUMS")
    lines = []
    for p in files:
        h = hashlib.md5()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        lines.append(f"{h.hexdigest()}  {p.relative_to(root).as_posix()}\n")
    (root / "MD5SUMS").write_text("".join(lines), encoding="utf-8")
    print(f"layout: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB under {root}; "
          f"inventory {len(inv)} of {len(rows)} listed; MD5SUMS written")


if __name__ == "__main__":
    main()
