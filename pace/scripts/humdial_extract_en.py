#!/usr/bin/env python3
"""Design 40.3 / 40.11 (sealed external test 2): the English filter for the HumDial-FDBench public test pack, written and
committed before any system runs on it (no model output exists when this runs).

Pack: Hugging Face ASLP-lab/HumDial-FDBench, revision ed1770a6265ffe9f0e5cd999290936ccab43482b, Humdial-Track2-Test.zip
(1,818,079,900 bytes, LFS sha256 50de11aeb1520301719d8784751ad1843b9764dc052de0b692566f87f9e3d995). The zip is not downloaded:
its central directory and the selected members are read with HTTP range requests (zipfile checks each member's CRC-32), so
the Chinese half and the zip itself never reach disk.

English filter: the pack splits the test set by language at the top level, test/en_test_nondev/ and test/cn_test_nondev/;
an item is English when its files are under test/en_test_nondev/. Only the four subsets of 40.3 are taken:
  talk_to_others             = Speech Directed to Others      (ids carry the pack's _add suffix)
  others_talk_to_user_after  = Third-party Speech, after
  others_talk_to_user_before = Third-party Speech, before    (no clean pass in the pack)
  ask                        = Interruption / Follow-up Question (the five interruption folders are ask, deny, repeat,
                               shift, wait; ask holds the follow-up questions)
Pack file roles (the official eval scripts' names in brackets): <id>.json = speech segments [<id>_sentence.json];
<id>_timestamp.json = word-timed transcript of the input [<id>.json]; clean_<id>.* the same for the clean input.

Layout written (FDB style, read by pilot_R/scripts/run_moshi_offline.py):
  OUT/<subset>/<id>/input.wav          the pack's <id>.wav, bytes unchanged (mono 16 kHz PCM-16; the official batch client
                                        feeds _mono(wav), i.e. this one channel)
  OUT/<subset>/<id>/clean_input.wav    the pack's clean_<id>.wav, where it exists
  OUT/<subset>/meta.json               {id: {sentence, input_transcript, clean_sentence?, clean_input_transcript?}}, the pack's json
  OUT/members.tsv                      zip member, CRC-32, size, md5 of the bytes written, destination
Usage (ICE login node): python -I -B humdial_extract_en.py --out $W/data/humdial_fdbench/en_test [--list_only]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

REV = "ed1770a6265ffe9f0e5cd999290936ccab43482b"
URL = f"https://huggingface.co/datasets/ASLP-lab/HumDial-FDBench/resolve/{REV}/Humdial-Track2-Test.zip"
ZIP_BYTES = 1818079900
SUBSETS = ["talk_to_others", "others_talk_to_user_after", "others_talk_to_user_before", "ask"]
PREFIX = "test/en_test_nondev/"


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url):
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            self.final = r.geturl()
        self.pos = 0
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        for k in range(5):
            try:
                req = urllib.request.Request(self.final, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "python-urllib"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    b = r.read()
                break
            except Exception:                      # noqa: BLE001
                if k == 4:
                    raise
                import time
                time.sleep(10 * (k + 1))
                try:                                   # the resolved CDN link is signed and expires: resolve it again
                    req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "python-urllib"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        self.final = r.geturl()
                except Exception:                  # noqa: BLE001
                    pass
        self.pos += len(b)
        self.fetched += len(b)
        return b

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def classify(name: str):
    """test/en_test_nondev/<subset>/<file> -> (subset, id, role) or None."""
    if not name.startswith(PREFIX) or name.endswith("/"):
        return None
    rest = name[len(PREFIX):].split("/")
    if len(rest) != 2 or rest[0] not in SUBSETS:
        return None
    m = re.match(r"^(clean_)?(\d{4}_\d{4}(?:_add)?)(_timestamp)?\.(wav|json)$", rest[1])
    if not m:
        raise ValueError(f"unexpected member {name}")
    clean, cid, ts, ext = bool(m.group(1)), m.group(2), bool(m.group(3)), m.group(4)
    if ext == "wav":
        if ts:
            raise ValueError(name)
        role = "clean_input.wav" if clean else "input.wav"
    else:
        role = ("clean_" if clean else "") + ("input_transcript" if ts else "sentence")
    return rest[0], cid, role


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--list_only", action="store_true")
    a = ap.parse_args()
    f = HttpRangeFile(URL)
    assert f.size == ZIP_BYTES, f"zip size {f.size} != {ZIP_BYTES}"
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    infos = z.infolist()
    langs = defaultdict(int)
    for i in infos:
        parts = i.filename.split("/")
        if len(parts) > 2 and parts[1]:
            langs[parts[1]] += 1
    sel = [(i, classify(i.filename)) for i in infos]
    sel = [(i, c) for i, c in sel if c is not None]
    items = defaultdict(lambda: defaultdict(dict))
    for i, (sub, cid, role) in sel:
        items[sub][cid][role] = i
    print(f"zip {f.size} bytes, {len(infos)} members; top-level folders {dict(langs)}; selected {len(sel)} members, "
          f"{sum(i.file_size for i, _ in sel) / 1e6:.1f} MB", flush=True)
    for sub in SUBSETS:
        roles = defaultdict(int)
        for cid, r in items[sub].items():
            for k in r:
                roles[k] += 1
        print(f"  {sub}: {len(items[sub])} items, roles {dict(roles)}", flush=True)
        bad = [cid for cid, r in items[sub].items() if "input.wav" not in r or "sentence" not in r or "input_transcript" not in r]
        assert not bad, (sub, bad[:5])
    if a.list_only:
        return
    out = Path(a.out)
    rows = []
    meta = {sub: defaultdict(dict) for sub in SUBSETS}
    for k, (info, (sub, cid, role)) in enumerate(sorted(sel, key=lambda t: t[0].header_offset)):   # zip order: fewer range requests
        b = z.read(info)                              # CRC-32 checked by zipfile
        if role.endswith(".wav"):
            d = out / sub / cid
            d.mkdir(parents=True, exist_ok=True)
            (d / role).write_bytes(b)
            dest = f"{sub}/{cid}/{role}"
        else:
            meta[sub][cid][role] = json.loads(b.decode("utf-8"))
            dest = f"{sub}/meta.json:{cid}.{role}"
        rows.append(f"{info.filename}\t{info.CRC:08x}\t{info.file_size}\t{hashlib.md5(b).hexdigest()}\t{dest}\n")
        if (k + 1) % 300 == 0:
            print(f"{k + 1}/{len(sel)} members, {f.fetched / 1e6:.0f} MB fetched", flush=True)
    for sub in SUBSETS:
        (out / sub / "meta.json").write_text(json.dumps({c: meta[sub][c] for c in sorted(meta[sub])}, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")
        print(f"{sub}: {len(meta[sub])} items in meta.json", flush=True)
    rows.sort()
    (out / "members.tsv").write_text("".join(rows), encoding="utf-8")
    print(f"done: {len(rows)} members written / folded into meta.json; {f.fetched / 1e6:.1f} MB fetched by range requests")


if __name__ == "__main__":
    sys.exit(main())
