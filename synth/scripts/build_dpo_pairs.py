#!/usr/bin/env python3
"""Rejected continuations for the DPO stage (design/dialogue_test.md section 27.2). Every sample of the rearranged ("listen") set
is the preferred continuation; this script writes, next to it, what the model must not do, aligned to the sample's own event:
  interruption sample (tag "me" + its response at the resume frame):
      (a) tag "other" + the no-event audio continuing from the pause point   (b) tag "me" + the same continuation (the error of 20.6)
      The continuation is the same script's side-talk sample's Moshi channel from that sample's resume frame on (both arms pause
      at the same point, so this is the clean answer from where it stopped), placed at the interruption sample's resume frame.
  side-talk sample (tag "other" + the clean answer continuing):
      tag "me" + the same script's interruption response (the interruption sample's Moshi channel from its resume frame on),
      placed at this sample's resume frame.
Both channels are the preferred sample's up to the tag frame; the user channel is the preferred sample's throughout; word times
move with their audio; the file keeps the preferred sample's length (the continuation is cut, or the floor is tiled on). The json
copies event / window / listen from the preferred sample, sets "tag" (same frame, the rejected token) and adds "dpo"
{"tag_frame", "frames", "variant", "continuation_from", "shift_s"}.

Output: <dst>/data_stereo/<set>_<id>_neg_<variant>.{wav,json} (set = v1 | v2, the listen sets reuse ids); lists <dst>/train_dpo_int.jsonl and train_dpo_st.jsonl (the preferred rows
of the given lists with "neg": [paths]); <dst>/dpo_summary.json. --check: user channel identical, Moshi identical before the tag
frame, tag token, continuation audio equal to its source, no word across the tag frame, alignments inside the file, and with
--finetune_dir PAD at the tag frame in the trainer's stream.

  python -I synth/scripts/build_dpo_pairs.py --list_int configs/v2_nall_int.jsonl --list_st configs/v2_nall_st.jsonl \
      --dst $W/data/synth/train_dlg_dpo_v1 --check --finetune_dir $W/moshi-finetune
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_listen_targets import FPS, FRAME, PAD, SR, read_wav, tile, write_wav  # noqa: E402


def set_tag(path: str) -> str:
    """v1 and v2 listen sets reuse sample ids (p001_int in both): the set directory's name tells them apart in the output ids."""
    return Path(path).parent.parent.name.replace("train_dlg_", "").replace("_listen", "")


def load_sample(path: str):
    p = Path(path)
    return read_wav(p), json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))


def frame_of(sec: float) -> int:
    return int(round(sec * FPS))


def snap(t: float) -> float:
    """A word time that lands within float noise of a frame boundary is moved 0.5 ms past it: the trainer's interleaver places a
    word at the frame t with start * fps < t + 1, so 34.8 s (434.99999... frames in float) would fall one frame early and put the
    end-of-padding marker on the tag frame."""
    t = round(t, 3)
    f = t * FPS
    if abs(f - round(f)) < 1e-6:
        return round(round(f) / FPS + 0.0005, 4)
    return t


def build_neg(xp: np.ndarray, jp: dict, xs: np.ndarray, js: dict, token: int, label: str, variant: str, src_path: str):
    """The rejected sample: preferred up to its resume frame, then the source's Moshi channel from the source's resume frame."""
    res_p, res_s = frame_of(jp["listen"]["resume_s"]), frame_of(js["listen"]["resume_s"])
    tag_f = jp["tag"]["frame"]
    T = len(xp)
    cont = xs[res_s * FRAME:, 0]
    need = T - res_p * FRAME
    if len(cont) >= need:
        cont = cont[:need]
        tiled = 0.0
    else:
        floor = xp[tag_f * FRAME: res_p * FRAME, 0]           # the preferred sample's own floor between the tag and the resume
        if len(floor) < FRAME:
            floor = xp[(tag_f - 1) * FRAME: res_p * FRAME, 0]
        tiled = (need - len(cont)) / SR
        cont = np.concatenate([cont, tile(floor, need - len(cont))])
    moshi = np.concatenate([xp[: res_p * FRAME, 0], cont])
    assert len(moshi) == T
    shift = (res_p - res_s) / FPS
    words = [w for w in jp["alignments"] if float(w[1][0]) < jp["listen"]["resume_s"] - 1e-6]
    for w in js["alignments"]:
        if float(w[1][0]) >= js["listen"]["resume_s"] - 1e-6:
            s, e = snap(float(w[1][0]) + shift), snap(float(w[1][1]) + shift)
            if s < T / SR:
                words.append([w[0], [s, min(e, round(T / SR, 3))], w[2]])
    js_out = {"alignments": words, "event": jp["event"], "window": jp.get("window"), "tag": {"frame": tag_f, "token": token, "label": label},
              "listen": jp.get("listen"), "dpo": {"tag_frame": tag_f, "frames": 25, "variant": variant, "continuation_from": src_path,
                                                 "shift_s": round(shift, 3), "floor_tiled_s": round(tiled, 2), "role": "rejected"}}
    return np.stack([moshi, xp[:, 1]], axis=1), js_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list_int", required=True, help="interruption samples (preferred): jsonl rows with path, pair_id, kind")
    ap.add_argument("--list_st", required=True, help="side-talk samples (preferred)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--token_me", type=int, default=1019)
    ap.add_argument("--token_other", type=int, default=850)
    ap.add_argument("--frames", type=int, default=25, help="recorded in the json: the DPO window is [tag frame, tag frame + frames)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    D = Path(args.dst).resolve()      # the lists carry absolute paths (the trainer runs from its own directory)
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    rows_int = [json.loads(l) for l in Path(args.list_int).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows_st = [json.loads(l) for l in Path(args.list_st).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows_int, rows_st = rows_int[: args.limit], [r for r in rows_st if r["pair_id"] in {x["pair_id"] for x in rows_int[: args.limit]} and Path(r["path"]).parent == Path(rows_int[0]["path"]).parent][: 4 * args.limit]

    def key(r):          # a script = (set directory, pair id): v1 and v2 reuse pair ids
        return (str(Path(r["path"]).parent), r["pair_id"])
    st_by = defaultdict(list)
    for r in rows_st:
        st_by[key(r)].append(r)
    int_by = {key(r): r for r in rows_int}
    stats, out_int, out_st, tiled = Counter(), [], [], []
    for r in rows_int:
        sts = st_by.get(key(r))
        if not sts:
            stats["int without a side-talk sample"] += 1
            continue
        src = next((s for s in sts if s["kind"] == "st_unrelated"), sts[0])
        xp, jp = load_sample(r["path"])
        xs, js = load_sample(src["path"])
        negs = []
        for variant, token, label in (("a", args.token_other, "other"), ("b", args.token_me, "me")):
            x, j = build_neg(xp, jp, xs, js, token, label, variant, src["path"])
            j["dpo"]["frames"] = args.frames
            cid = f"{set_tag(r['path'])}_{Path(r['path']).stem}_neg_{variant}"
            write_wav(D / "data_stereo" / f"{cid}.wav", x)
            (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
            negs.append(str(D / "data_stereo" / f"{cid}.wav"))
            tiled.append(j["dpo"]["floor_tiled_s"])
        out_int.append(dict(r, neg=negs))
        stats["int pairs"] += 1
    for r in rows_st:
        it = int_by.get(key(r))
        if not it:
            stats["side-talk without an interruption sample"] += 1
            continue
        xp, jp = load_sample(r["path"])
        xs, js = load_sample(it["path"])
        x, j = build_neg(xp, jp, xs, js, args.token_me, "me", "st", it["path"])
        j["dpo"]["frames"] = args.frames
        cid = f"{set_tag(r['path'])}_{Path(r['path']).stem}_neg_st"
        write_wav(D / "data_stereo" / f"{cid}.wav", x)
        (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
        out_st.append(dict(r, neg=[str(D / "data_stereo" / f"{cid}.wav")]))
        tiled.append(j["dpo"]["floor_tiled_s"])
        stats["st pairs"] += 1
    for name, rows in (("train_dpo_int.jsonl", out_int), ("train_dpo_st.jsonl", out_st)):
        with open(D / name, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    summary = {"design": "design/dialogue_test.md section 27.2", "lists": [args.list_int, args.list_st], "stats": dict(stats),
               "rejected_files": 2 * len(out_int) + len(out_st), "dpo_frames": args.frames,
               "floor_tiled_s": {"share_nonzero": round(sum(1 for t in tiled if t > 0) / max(1, len(tiled)), 3), "median_nonzero": round(statistics.median([t for t in tiled if t > 0]), 2) if any(t > 0 for t in tiled) else 0},
               "rule": "rejected = preferred up to its resume frame (event end + 3; the tag frame at event end + 1 keeps its floor), then the source's Moshi channel from "
                       "the source's resume frame; interruption (a) tag other + the side-talk sample's continuation (clean answer from the shared pause point), "
                       "(b) tag me + the same; side-talk: tag me + the interruption sample's response; user channel unchanged; length unchanged"}
    (D / "dpo_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if args.check:
        inter = None
        if args.finetune_dir:
            sys.path.insert(0, args.finetune_dir)
            from finetune.data.interleaver import Interleaver   # noqa: E402
            from moshi.models import loaders                     # noqa: E402
            spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
            inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
        check(out_int + out_st, inter)


def check(rows, inter):
    bad, n = Counter(), 0
    for r in rows:
        xp, jp = load_sample(r["path"])
        for neg in r["neg"]:
            n += 1
            xn, jn = load_sample(neg)
            if len(xn) != len(xp):
                bad["length differs"] += 1
                continue
            if not np.array_equal(xn[:, 1], xp[:, 1]):
                bad["user channel differs"] += 1
            k = jp["tag"]["frame"] * FRAME
            if not np.array_equal(xn[:k, 0], xp[:k, 0]):
                bad["Moshi channel differs before the tag frame"] += 1
            if jn["tag"]["frame"] != jp["tag"]["frame"]:
                bad["tag frame differs"] += 1
            if jn["dpo"]["variant"] == "b" and jn["tag"]["token"] != jp["tag"]["token"]:
                bad["variant b tag not the preferred tag"] += 1
            if jn["dpo"]["variant"] in ("a", "st") and jn["tag"]["token"] == jp["tag"]["token"]:
                bad["variant a / st tag equals the preferred tag"] += 1
            xs, js = load_sample(jn["dpo"]["continuation_from"])
            res_p, res_s = frame_of(jp["listen"]["resume_s"]), frame_of(js["listen"]["resume_s"])
            m = min(len(xn) - res_p * FRAME, len(xs) - res_s * FRAME)
            if not np.array_equal(xn[res_p * FRAME: res_p * FRAME + m, 0], xs[res_s * FRAME: res_s * FRAME + m, 0]):
                bad["continuation differs from its source"] += 1
            words = sorted((float(w[1][0]), float(w[1][1]), w[0]) for w in jn["alignments"])
            tag_f = jn["tag"]["frame"]
            if any(s < tag_f / FPS < e for s, e, _ in words):
                bad["word spans the tag frame"] += 1
            if any(e > len(xn) / SR + 1e-6 or s < 0 for s, e, _ in words):
                bad["word outside the file"] += 1
            pre_p = [w for w in jp["alignments"] if float(w[1][0]) < jp["listen"]["resume_s"] - 1e-6]
            pre_n = [w for w in jn["alignments"] if float(w[1][0]) < jp["listen"]["resume_s"] - 1e-6]
            if pre_p != pre_n:
                bad["words before the resume differ"] += 1
            if inter is not None:
                stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in words], len(xn) / SR)[0, 0].tolist()
                if tag_f >= len(stream) or stream[tag_f] != PAD:
                    bad["tag frame not PAD in the trainer's stream"] += 1
    print(f"check: {n} rejected samples; problems: {dict(bad) or 'none'}")
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
