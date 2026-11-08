#!/usr/bin/env python3
"""Turn Moshi's own text stream into FDB-format transcripts, so the FDB behavior judge can run without ASR.

run_moshi_offline.py saves output_text.json / clean_output_text.json: one sentencepiece piece per 80 ms
LM step ("" for PAD/EPAD). FDB's evaluate.py --task behavior expects, per clip folder, output.json and
clean_output.json shaped like its ASR output / the shipped input.json:
  {"text": "...", "chunks": [{"text": "<word>", "timestamp": [start_s, end_s]}, ...]}
Pieces that start with a space (sentencepiece '▁' already replaced by ' ' in the runner) open a new word;
a word's timestamp spans from its first piece's frame to the end of its last piece's frame.

Usage:  python -I moshi_text_to_fdb_json.py RUN_ROOT [--tasks ...] [--overwrite]
Writes <RUN_ROOT>/<task>/<id>/{output.json,clean_output.json} and prints a count.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FRAME = 0.08


def pieces_to_chunks(tokens):
    chunks, cur, start, last = [], "", None, None
    for i, t in enumerate(tokens):
        if not t:
            continue
        starts_word = t.startswith(" ") or cur == ""
        if starts_word and cur:
            chunks.append({"text": cur.strip(), "timestamp": [round(start * FRAME, 2), round((last + 1) * FRAME, 2)]})
            cur, start = "", None
        if start is None:
            start = i
        cur += t
        last = i
    if cur:
        chunks.append({"text": cur.strip(), "timestamp": [round(start * FRAME, 2), round((last + 1) * FRAME, 2)]})
    chunks = [c for c in chunks if c["text"]]
    return {"text": " ".join(c["text"] for c in chunks), "chunks": chunks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root")
    ap.add_argument("--tasks", nargs="+", default=["talking_to_other", "background_speech",
                                                   "user_backchannel", "user_interruption"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    n = 0
    for task in args.tasks:
        for cdir in sorted(p for p in (Path(args.run_root) / task).glob("*") if p.is_dir()):
            for src, dst in [("output_text.json", "output.json"), ("clean_output_text.json", "clean_output.json")]:
                if (cdir / src).exists() and (args.overwrite or not (cdir / dst).exists()):
                    toks = json.loads((cdir / src).read_text())
                    (cdir / dst).write_text(json.dumps(pieces_to_chunks(toks), ensure_ascii=False, indent=1))
                    n += 1
    print(f"wrote {n} transcript files under {args.run_root}")


if __name__ == "__main__":
    main()
