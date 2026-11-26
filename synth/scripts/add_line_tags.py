#!/usr/bin/env python3
"""Design 41.2 (the small trial lora_dlg_ctx2d_nall_s0): a decision tag after EVERY user / other-person line, not only after the event.

The training samples' user channel (right) is digital silence between the lines (the layout's TTS lines, padded to whole 80 ms frames,
separated by the scheduler's waits), so the lines are the non-zero stretches of that channel; gaps shorter than --gap_s inside a line
are merged. Each stretch ends at frame ceil(end / 0.08) and gets a tag at that frame + 1 (the existing convention: the event's tag sits
at event end + 1). Labels by arm, in line order:
  int                 me, me, me, me                     (turn1, turn2, question, the interruption)
  st_unrelated / st_related   me, me, me, other           (…, the side-talk line)
  st_*+r_far          me, me, me, other, other           (…, the side-talk line, the other person's reply)
  ctx_me              me, me, [other,] me                 (turn1, turn2 to the assistant, [the other person's announcement], the event)
  ctx_other           me, other, other, other            (turn1, turn2 to the other person, the other person's reply, the event)
A sample whose stretch count is not the arm's is dropped and counted; the last stretch's tag must equal the json's existing "tag" frame
(sanity), else dropped and counted. The new json keeps every field and adds "tags": [{frame, token, label, line}] for the extra tags
(the event's tag stays in "tag", so every other consumer is unchanged; the trainer patch applies both). With --finetune_dir every new tag
frame is checked to be PAD in the trainer's text stream; a non-PAD frame drops the sample and is reported (design 41.2: never silently
skipped). Output: <dst>/data_stereo/<name>.json + a symlink to the wav, <dst>/<list name> with the new paths, <dst>/line_tags_summary.json.

  python -I synth/scripts/add_line_tags.py --lists $W/configs/lora_dlg_ctx2_nall_s0_7232060.train{0,1,2,3}.jsonl --dst $W/data/synth/train_ctx2d_v1 \
      --check --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np

SR = 24000
FRAME = 1920
FPS = SR / FRAME
PAD = 3
LABELS = {"int": ["me", "me", "me", "me"], "st_unrelated": ["me", "me", "me", "other"], "st_related": ["me", "me", "me", "other"],
          "st_unrelated+r_far": ["me", "me", "me", "other", "other"], "st_related+r_far": ["me", "me", "me", "other", "other"],
          "ctx_me": {3: ["me", "me", "me"], 4: ["me", "me", "other", "me"]}, "ctx_other": ["me", "other", "other", "other"]}


def stretches(user: np.ndarray, gap_s: float):
    nz = np.flatnonzero(user != 0)
    if not len(nz):
        return []
    br = np.flatnonzero(np.diff(nz) > gap_s * SR)
    starts = [nz[0]] + [nz[i + 1] for i in br]
    ends = [nz[i] for i in br] + [nz[-1]]
    return [(int(s), int(e) + 1) for s, e in zip(starts, ends)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--gap_s", type=float, default=0.4)
    ap.add_argument("--token_me", type=int, default=1019)
    ap.add_argument("--token_other", type=int, default=850)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    D = Path(a.dst).resolve()
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    inter = None
    if a.check and a.finetune_dir:
        sys.path.insert(0, a.finetune_dir)
        from finetune.data.interleaver import Interleaver   # noqa: E402
        from moshi.models import loaders                     # noqa: E402
        spm = loaders.CheckpointInfo.from_hf_repo(a.hf_repo).get_text_tokenizer()
        inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
    stats, per_list, dropped = Counter(), {}, []
    n_tags = Counter()
    for lp in a.lists:
        rows = [json.loads(l) for l in Path(lp).read_text(encoding="utf-8").splitlines() if l.strip()]
        if a.limit:
            rows = rows[: a.limit]
        out = []
        for r in rows:
            p = Path(r["path"])
            js = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            kind = r.get("kind") or r.get("arm")
            with wave.open(str(p), "rb") as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
            st = stretches(x[:, 1], a.gap_s)
            lab = LABELS.get(kind)
            if isinstance(lab, dict):
                lab = lab.get(len(st))
            if lab is None or len(lab) != len(st):
                stats[f"dropped: {kind} has {len(st)} lines"] += 1
                dropped.append((r["path"], f"{len(st)} lines"))
                continue
            T = len(x) / SR
            tags = []
            for (s, e), label in zip(st, lab):
                end_f = int(math.ceil(e / FRAME - 1e-9))
                tags.append({"frame": end_f + 1, "token": a.token_me if label == "me" else a.token_other, "label": label,
                             "line": {"start": round(s / SR, 3), "end": round(e / SR, 3)}})
            if tags[-1]["frame"] != int(js["tag"]["frame"]):
                stats["dropped: last line's tag frame differs from the json's tag"] += 1
                dropped.append((r["path"], f"last tag {tags[-1]['frame']} vs json {js['tag']['frame']}"))
                continue
            if tags[-1]["token"] != int(js["tag"]["token"]):
                stats["dropped: last line's label differs from the json's tag"] += 1
                dropped.append((r["path"], "label mismatch at the event"))
                continue
            extra = tags[:-1]
            if inter is not None:
                stream = inter.prepare_item([(w[0], (float(w[1][0]), float(w[1][1])), w[2]) for w in js["alignments"]], T)[0, 0].tolist()
                bad = [t for t in extra if t["frame"] >= len(stream) or stream[t["frame"]] != PAD]
                if bad:
                    stats["dropped: a line's tag frame is not PAD in the trainer's stream"] += 1
                    dropped.append((r["path"], f"not PAD at frames {[t['frame'] for t in bad]} (stream {[stream[t['frame']] if t['frame'] < len(stream) else None for t in bad]})"))
                    continue
            js2 = dict(js)
            js2["tags"] = extra
            js2["line_tags"] = {"design": "design/dialogue_test.md section 41.2", "rule": "one tag after every user / other line (frame = ceil(line end) + 1); the event's tag stays in 'tag'",
                                "lines": len(tags), "labels": lab}
            dst_wav = D / "data_stereo" / p.name
            if not dst_wav.exists():
                os.symlink(p, dst_wav)
            (D / "data_stereo" / p.with_suffix(".json").name).write_text(json.dumps(js2, ensure_ascii=False), encoding="utf-8")
            out.append(dict(r, path=str(dst_wav)))
            stats[f"written {kind}"] += 1
            n_tags[len(tags)] += 1
        name = Path(lp).name
        (D / name).write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
        per_list[name] = {"in": len(rows), "out": len(out)}
    summary = {"stats": dict(stats), "lists": per_list, "tags_per_sample": dict(n_tags), "dropped": dropped[:50], "n_dropped": len(dropped), "args": vars(a)}
    (D / "line_tags_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
