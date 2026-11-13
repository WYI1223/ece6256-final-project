#!/usr/bin/env python3
"""Turn Moshi's own text stream into FDB-format transcripts, so the FDB behavior judge can run without ASR.

run_moshi_offline.py saves output_text.json / clean_output_text.json: one sentencepiece piece per 80 ms
LM step ("" for PAD/EPAD). FDB's evaluate.py --task behavior expects, per clip folder, output.json and
clean_output.json shaped like its ASR output / the shipped input.json:
  {"text": "...", "chunks": [{"text": "<word>", "timestamp": [start_s, end_s]}, ...]}
Pieces that start with a space (sentencepiece '▁' already replaced by ' ' in the runner) open a new word;
a word's timestamp spans from its first piece's frame to the end of its last piece's frame.

Usage:  python -I moshi_text_to_fdb_json.py RUN_ROOT [--tasks ...] [--overwrite] [--cut_to_q2]
Writes <RUN_ROOT>/<task>/<id>/{output.json,clean_output.json} and prints a count.
--cut_to_q2 (two-segment clips of design/clarify_once.md section 4): output.json / clean_output.json keep only the words
starting at or after the second question (metadata.json "q2"[0]), which is all FDB's judge should see; the complete
transcripts go to output_full.json / clean_output_full.json for the descriptive reading of the first segment.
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
    ap.add_argument("--cut_to_q2", action="store_true", help="keep only words from the second question on (metadata q2[0])")
    args = ap.parse_args()
    n = 0
    for task in args.tasks:
        for cdir in sorted(p for p in (Path(args.run_root) / task).glob("*") if p.is_dir()):
            cut = None
            if args.cut_to_q2 and (cdir / "metadata.json").exists():
                cut = json.loads((cdir / "metadata.json").read_text(encoding="utf-8")).get("q2", [None])[0]
            for src, dst in [("output_text.json", "output.json"), ("clean_output_text.json", "clean_output.json")]:
                if (cdir / src).exists() and (args.overwrite or not (cdir / dst).exists()):
                    toks = json.loads((cdir / src).read_text())
                    full = pieces_to_chunks(toks)
                    if cut is not None:
                        (cdir / dst.replace(".json", "_full.json")).write_text(json.dumps(full, ensure_ascii=False, indent=1))
                        kept = [c for c in full["chunks"] if c["timestamp"][0] >= cut]
                        full = {"text": " ".join(c["text"] for c in kept), "chunks": kept}
                    (cdir / dst).write_text(json.dumps(full, ensure_ascii=False, indent=1))
                    n += 1
    print(f"wrote {n} transcript files under {args.run_root}")


if __name__ == "__main__":
    main()
