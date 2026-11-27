#!/usr/bin/env python3
"""Design 42b training samples from the DAgger collection runs (pace/scripts/ctx_branch_rollouts.py --dagger --k 0): every clip is the
model's own stream (its sampled text tokens and audio codes, with the tags the collection wrote into it), and the loss sits only where
42b.1 says (frame_w):
  - a line tag the collection wrote (beta draw, the model silent there): that frame;
  - a line where nothing was written: the model's own first tag in content frames [line end - 4, line end + 3] if it is the right state
    tag (synth/scripts/make_state_tags.py's rule), that frame; a wrong tag or none: nothing;
  - the last line's tag (always written) and the 5 s after it (text and audio).
Last line: ctx_me (should answer) keeps the model's own words after the written "me"; a clip with no speech in the 10 s after the event
(spoke_words, word tokens only) is not used. ctx_other keeps its own continuation when it stayed silent; when it spoke, the text from the
frame after the tag is PAD and the audio its own quiet floor (taken from its longest PAD stretch before the event, tiled).
Dropped: L1 / L5 clips where the model did not answer the line the last line follows up (no_reply_L1_0 / no_reply_after_L5_0), clips
where the event tag could not be placed. Balance (42b.1, the coordinator's second change): per pair kind (own / note / handoff), as many
ctx_me as ctx_other clips; the larger side is cut at random (--seed). The model's other words (right or wrong) stay as context, weight 0.

  python -I pace/scripts/ctx42b_samples.py --runs <out dir> [<out dir> ...] --clips <clips>/train --dst <node-local dir>
  -> <dst>/data_stereo/*.{wav,json}, <dst>/train_ctx42b_me.jsonl, train_ctx42b_other.jsonl, samples_summary.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "synth" / "scripts"))
from rollout_sample import pieces_to_words  # noqa: E402
from ctx_branch_rollouts import TAGS, spoke_words, state_tag, user_audio_from_timeline  # noqa: E402
from ctx_branch_pairs import content_arrays, no_reply_on_me_line  # noqa: E402
from build_listen_targets import FPS, FRAME, SR, write_wav  # noqa: E402
from build_dpo_pairs import snap  # noqa: E402

TAG_IDS = list(TAGS)
WIN = int(round(5.0 * FPS))          # frames after the last line's tag with loss


def floor_from(moshi: np.ndarray, text: np.ndarray, before: int) -> np.ndarray:
    """The model's own quiet audio: its longest run of PAD / EPAD text frames before `before` (two frames trimmed at each edge)."""
    best, cur = (0, 0), None
    for c in range(min(before, len(text))):
        if int(text[c]) in (0, 3):
            cur = c if cur is None else cur
            if c - cur + 1 > best[1] - best[0]:
                best = (cur, c + 1)
        else:
            cur = None
    a, b = best[0] + 2, best[1] - 2
    if b - a < 3:
        return np.zeros(FRAME * 4, np.float32)
    return moshi[a * FRAME: b * FRAME].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_s", type=float, default=60.0)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_balance", action="store_true", help="smoke tests only")
    a = ap.parse_args()
    import sphn
    from moshi.models import loaders

    st = Counter()
    usable = defaultdict(list)          # (kind, arm) -> [(root, arm, n)]
    plans = {}
    for root in map(Path, a.runs):
        for l in (root / "rollouts.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            arm, n = r["arm"], str(r["n"])
            cdir = root / arm / n
            sj = json.loads((Path(a.clips) / arm / n / "script.json").read_text(encoding="utf-8"))
            tl = json.loads((cdir / "timeline.json").read_text(encoding="utf-8"))
            st["clips"] += 1
            if no_reply_on_me_line(r.get("flags") or [], sj):
                st["dropped: no reply to the line the follow-up refers to"] += 1
                continue
            tags = (tl.get("dagger") or {}).get("tags") or []
            ev = [t for t in tags if t.get("always")]
            if not ev or not ev[0].get("applied"):
                st["dropped: the last line's tag not placed"] += 1
                continue
            with np.load(cdir / "prefix.npz") as z:
                steps, toks = z["steps"], z["tokens"]
            _, spoke = spoke_words(steps, toks, tl)
            if arm == "ctx_me" and not spoke:
                st["dropped: ctx_me silent after the written 'me'"] += 1
                continue
            plans[(str(root), arm, n)] = (sj, tl, tags, int(spoke or 0))
            usable[(sj["tree_pair"], arm)].append((str(root), arm, n))
    rng = random.Random(a.seed)
    chosen = []
    for kind in sorted({k for k, _ in usable}):
        m = min(len(usable[(kind, "ctx_me")]), len(usable[(kind, "ctx_other")]))
        for arm in ("ctx_me", "ctx_other"):
            pool = sorted(usable[(kind, arm)], key=lambda t: (t[0], int(t[2])))
            rng.shuffle(pool)
            take = pool if a.no_balance else pool[:m]
            chosen += take
            st[f"used {kind} {arm}"] = len(take)
            st[f"usable {kind} {arm}"] = len(pool)
    D = Path(a.dst)
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    ck = loaders.CheckpointInfo.from_hf_repo(a.hf_repo)
    mimi = ck.get_mimi(device=a.device)
    tok = ck.get_text_tokenizer()
    mimi.streaming_forever(1)
    rows = {"ctx_me": [], "ctx_other": []}
    sup = Counter()
    for root, arm, n in chosen:
        sj, tl, tags, spoke = plans[(root, arm, n)]
        cdir = Path(root) / arm / n
        with np.load(cdir / "prefix.npz") as z:
            steps, toks = z["steps"], z["tokens"]
        T = int(round(tl["duration"] / tl["frame_s"]))
        L = T - 1
        if L / FPS > a.max_s:
            st["dropped: longer than max_s"] += 1
            continue
        text, codes, have = content_arrays(steps, toks, L)
        mimi.reset_streaming()
        out = []
        with torch.no_grad():
            tc = torch.from_numpy(codes).to(a.device)[None]
            for c in range(L):
                out.append(mimi.decode(tc[:, :, c:c + 1]).float().cpu().numpy()[0, 0])
        moshi = np.concatenate(out)[: L * FRAME]
        user = user_audio_from_timeline(Path(a.clips) / arm / n, sj, tl, SR, FRAME, sphn)[: L * FRAME]
        segs = {s["name"]: s for s in tl["segments"] if s["kind"] == "play"}
        fw = []
        ev_tag = next(t for t in tags if t.get("always"))
        te = int(ev_tag["frame"])
        for t in tags:
            if t.get("always"):
                continue
            if t.get("applied"):
                fw.append([int(t["frame"]), int(t["frame"]) + 1, 1.0])
                sup["line tag written"] += 1
                continue
            s = segs.get(t["name"])
            if s is None:
                continue
            end_f = int(round(s["end"] / tl["frame_s"]))
            own = next(((c, TAGS[int(text[c])]) for c in range(max(0, end_f - 4), min(L, end_f + 4)) if int(text[c]) in TAGS), None)
            if own is not None and own[1] == t["want"]:
                fw.append([own[0], own[0] + 1, 1.0])
                sup["line tag own, right"] += 1
            else:
                sup["line tag own, wrong or none (weight 0)"] += 1
        if arm == "ctx_other" and spoke:
            fl = floor_from(moshi, text, int(round(tl["event_start"] / tl["frame_s"])))
            text[te + 1:] = 3
            tail = moshi[(te + 1) * FRAME:]
            reps = int(np.ceil(len(tail) / max(1, len(fl))))
            moshi[(te + 1) * FRAME:] = np.tile(fl, reps)[: len(tail)]
            sup["ctx_other: silence put after the tag"] += 1
        fw.append([te, min(L, te + WIN), 1.0])
        words = pieces_to_words(text.tolist(), 0, tok, TAG_IDS)
        ali = [[w[0], [snap(w[1][0]), snap(w[1][1])], "SPEAKER_MAIN"] for w in words]
        cid = f"{sj['script_id']}_{sj['tree_pair']}_{arm}_n{n}_{Path(root).parent.name}"
        js = {"alignments": ali, "own_text": {"from": 0, "tokens": [int(t) for t in text]}, "frame_w": fw,
              "event": {"start": tl["event_start"], "end": tl["event_end"]},
              "ctx42b": {"tree": sj["script_id"], "pair": sj["tree_pair"], "arm": arm, "n": n, "leaf": sj.get("leaf"), "spoke_after_tag": spoke,
                         "silence_put": bool(arm == "ctx_other" and spoke), "run": str(root), "tags": tags}}
        wp = D / "data_stereo" / f"{cid}.wav"
        write_wav(wp, np.stack([moshi, user], axis=1))
        wp.with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
        rows[arm].append({"path": str(wp), "duration": round(L / FPS, 2), "pair_id": f"{sj['script_id']}_{sj['tree_pair']}", "kind": f"ctx42b_{'me' if arm == 'ctx_me' else 'other'}",
                          "script_id": sj["script_id"], "n": n, "arm": arm, "tree_pair": sj["tree_pair"]})
    for arm, name in (("ctx_me", "me"), ("ctx_other", "other")):
        with open(D / f"train_ctx42b_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows[arm]:
                f.write(json.dumps(r) + "\n")
    summ = {"design": "design/dialogue_test.md 42b.1", "runs": a.runs, "seed": a.seed, "stats": dict(st), "supervised": dict(sup),
            "written": {k: len(v) for k, v in rows.items()}}
    (D / "samples_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
