#!/usr/bin/env python3
"""Design 42.1 pairs: from the K continuations pace/scripts/ctx_branch_rollouts.py sampled at the event of each tree clip, one
(preferred, rejected) pair per clip whose group holds both a correct and a wrong continuation. Correct = spoke after the event on a
ctx_me clip (the leaf whose last line is for the assistant), stayed silent on a ctx_other clip: >= 0.5 s of voiced word tokens in the 10 s
after the event (dialogue_checks.py's spoke_after_event without the tag tokens; recomputed here from the saved tokens).

Rules (written in 42.1 before any rollout):
  - a clip whose prefix has a "no_reply" flag on a user line meant for the assistant (the opening line, the question of L1 / L5) gives
    no pair (the follow-up has nothing to follow), counted;
  - within a group: the preferred is a random correct continuation, the rejected a random wrong one (seeded by the clip); no
    constructed continuation is ever used;
  - balance: per pair kind (own / note / handoff), as many "answer" pairs (ctx_me) as "stay silent" pairs (ctx_other), the larger side
    cut at random (seeded); then at most --cap pairs, cut per kind in proportion, the two directions kept equal.
Sample (one per continuation): wav channel 0 = Moshi's own audio (its sampled codes decoded with Mimi in streaming order), channel 1 =
the user channel as the scheduler fed it (rebuilt from the timeline, checked against the clip); length = the fed frames - 1 (content
frames 0 .. T - 2, the last step's row does not exist). json: "alignments" (words from the sampled text, for the loader), "own_text"
{"from": 0, "tokens": the sampled text token of every content frame} (pace/patches/moshi_finetune_own_text.py writes them into the
trainer's text stream, so the trainer sees exactly what the model said, its own tags included), "event" (the last line; frame
weights), "dpo" {"tag_frame": the first content frame where the two texts differ (the window start), "frames"}, "ctx42" (provenance).
Checks per pair (hard errors): same length; user channels identical; Moshi channels identical before the snapshot's content frame;
text identical before the window; window inside the sample; sample <= --max_s.

  python -I pace/scripts/ctx_branch_pairs.py --rollouts <dir> [<dir> ...] --clips <clips>/train --dst <node-local dir> --cap 400
  -> <dst>/data_stereo/*.{wav,json}, <dst>/train_ctx42.jsonl (rows with "neg"), <dst>/pairs_summary.json
"""
from __future__ import annotations

import argparse
import hashlib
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
from ctx_branch_rollouts import spoke_words, user_audio_from_timeline  # noqa: E402
from build_listen_targets import FPS, FRAME, SR, write_wav  # noqa: E402
from build_dpo_pairs import snap  # noqa: E402

TAG_IDS = [1019, 850, 1443]


def me_lines(sj: dict) -> set:
    """The leaf's own user lines meant for the assistant: the question of L1 / L5, whose answer the last line follows up (38.1). The
    opening line of the prefix is not one of them (fixed after the smoke, before any training: the smoke dropped 8 of 12 clips for a
    missing reply to the opening, which the follow-up does not refer to)."""
    return {e["name"] for e in sj.get("items", []) if e.get("who") == "user" and e.get("tag") == "me" and not e["name"].startswith("p_")}


def no_reply_on_me_line(flags, sj) -> bool:
    mine = me_lines(sj)
    for f in flags:
        for pre in ("no_reply_after_", "no_reply_"):
            if f.startswith(pre) and f[len(pre):] in mine:
                return True
    return False


def content_arrays(rows_steps: np.ndarray, rows_tok: np.ndarray, n_content: int):
    text = np.full(n_content, 3, np.int64)
    codes = np.zeros((rows_tok.shape[1] - 1, n_content), np.int64)
    have = np.zeros(n_content, bool)
    for s, r in zip(rows_steps, rows_tok):
        c = int(s) - 1
        if 0 <= c < n_content:
            text[c] = int(r[0])
            codes[:, c] = r[1:]
            have[c] = True
    return text, codes, have


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--clips", required=True, help="the clip dir the rollouts ran on (<arm>/<n>/script.json, lines/)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_s", type=float, default=60.0)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry", action="store_true", help="select and count only (no audio)")
    ap.add_argument("--no_balance", action="store_true", help="smoke tests only: keep every mixed group (no balancing, no cap)")
    a = ap.parse_args()
    import sphn

    rows = []
    for root in a.rollouts:
        for l in (Path(root) / "rollouts.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                r["root"] = root
                rows.append(r)
    groups = defaultdict(dict)
    for r in rows:
        if r.get("k") is not None:
            groups[(r["arm"], str(r["n"]))][int(r["k"])] = r
    # the reward from the saved tokens, word tokens only (42.1, fixed after the smoke): rollout_<k> rows get "spoke_words"
    for (arm, n), g in groups.items():
        for k, r in g.items():
            cdir = Path(r["root"]) / arm / n
            tl = json.loads((cdir / f"timeline_{k}.json").read_text(encoding="utf-8"))
            with np.load(cdir / "prefix.npz") as z:
                st0, tk0 = z["steps"], z["tokens"]
            with np.load(cdir / f"branch_{k}.npz") as z:
                st1, tk1 = z["steps"], z["tokens"]
            r["word_speech_after_event_10s"], r["spoke_words"] = spoke_words(np.concatenate([st0, st1]), np.concatenate([tk0, tk1]), tl)
    st = Counter()
    cand = defaultdict(list)             # (kind, arm) -> [(arm, n, k_pos, k_neg, root)]
    for (arm, n), g in sorted(groups.items()):
        st["clips"] += 1
        sj = json.loads((Path(a.clips) / arm / n / "script.json").read_text(encoding="utf-8"))
        any_r = next(iter(g.values()))
        if no_reply_on_me_line(any_r.get("flags") or [], sj):
            st["no pair: no reply on a line meant for the assistant"] += 1
            continue
        want = 1 if arm == "ctx_me" else 0
        good = sorted(k for k, r in g.items() if int(r["spoke_words"]) == want and int(r.get("tail_full", 1)))
        bad = sorted(k for k, r in g.items() if int(r["spoke_words"]) != want and int(r.get("tail_full", 1)))
        st[f"groups {arm}: all correct" if not bad else (f"groups {arm}: all wrong" if not good else f"groups {arm}: mixed")] += 1
        if not good or not bad:
            continue
        rng = random.Random(int(hashlib.sha1(f"{arm}|{n}|{a.seed}".encode()).hexdigest()[:8], 16))
        cand[(sj["tree_pair"], arm)].append((arm, n, rng.choice(good), rng.choice(bad), any_r["root"], sj["script_id"], sj["tree_pair"]))
    rng = random.Random(a.seed)
    kinds = sorted({k for k, _ in cand})
    per_kind = {}
    for kind in kinds:
        m = min(len(cand[(kind, "ctx_me")]), len(cand[(kind, "ctx_other")]))
        if a.no_balance:
            m = max(len(cand[(kind, "ctx_me")]), len(cand[(kind, "ctx_other")]))
        per_kind[kind] = m
        st[f"balanced {kind}: per direction"] = m
    total = 2 * sum(per_kind.values())
    if total > a.cap and not a.no_balance:
        scale = a.cap / total
        per_kind = {k: int(np.floor(v * scale)) for k, v in per_kind.items()}
    chosen = []
    for kind in kinds:
        for arm in ("ctx_me", "ctx_other"):
            pool = sorted(cand[(kind, arm)], key=lambda t: int(t[1]))
            rng.shuffle(pool)
            chosen += pool[: per_kind[kind]]
    st["pairs"] = len(chosen)
    summary = {"design": "design/dialogue_test.md 42.1", "rollouts": a.rollouts, "cap": a.cap, "seed": a.seed, "stats": dict(st),
               "per_kind_per_direction": per_kind, "candidates": {f"{k}|{arm}": len(v) for (k, arm), v in sorted(cand.items())}}
    D = Path(a.dst)
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    if a.dry:
        (D / "pairs_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(json.dumps(summary, indent=1))
        return
    from moshi.models import loaders
    ck = loaders.CheckpointInfo.from_hf_repo(a.hf_repo)
    mimi = ck.get_mimi(device=a.device)
    tok = ck.get_text_tokenizer()
    mimi.streaming_forever(1)

    def decode(codes: np.ndarray) -> np.ndarray:
        mimi.reset_streaming()
        out = []
        with torch.no_grad():
            t = torch.from_numpy(codes).to(a.device)[None]
            for c in range(codes.shape[1]):
                out.append(mimi.decode(t[:, :, c:c + 1]).float().cpu().numpy()[0, 0])
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    out_rows, bad = [], Counter()
    for arm, n, kp, kn, root, tid, kind in chosen:
        cdir, sdir = Path(root) / arm / n, Path(a.clips) / arm / n
        sj = json.loads((sdir / "script.json").read_text(encoding="utf-8"))
        with np.load(cdir / "prefix.npz") as z:
            pst, ptk = z["steps"], z["tokens"]
        built = {}
        for role, k in (("pos", kp), ("neg", kn)):
            tl = json.loads((cdir / f"timeline_{k}.json").read_text(encoding="utf-8"))
            with np.load(cdir / f"branch_{k}.npz") as z:
                bst, btk = z["steps"], z["tokens"]
            T = int(round(tl["duration"] / tl["frame_s"]))
            L = T - 1
            text, codes, have = content_arrays(np.concatenate([pst, bst]), np.concatenate([ptk, btk]), L)
            if not have.all():
                bad["content frames missing"] += 1
            user = user_audio_from_timeline(sdir, sj, tl, SR, FRAME, sphn)[: L * FRAME]
            moshi = decode(codes)[: L * FRAME]
            if len(moshi) < L * FRAME:
                moshi = np.pad(moshi, (0, L * FRAME - len(moshi)))
            built[role] = {"tl": tl, "k": k, "L": L, "text": text, "user": user, "moshi": moshi, "snap": int(tl["snapshot_step"])}
        p, q = built["pos"], built["neg"]
        if p["L"] != q["L"]:
            bad["length differs"] += 1
            continue
        L = p["L"]
        if not np.array_equal(p["user"], q["user"]):
            bad["user channel differs"] += 1
            continue
        s0 = max(0, p["snap"] - 1)                      # content frames < snapshot step - 1 come from identical codes
        if not np.allclose(p["moshi"][: s0 * FRAME], q["moshi"][: s0 * FRAME], atol=1e-3):
            bad["Moshi channel differs before the snapshot"] += 1
            continue
        q["moshi"][: s0 * FRAME] = p["moshi"][: s0 * FRAME]   # identical codes; any float noise of the decoder removed
        diff = np.nonzero(p["text"] != q["text"])[0]
        if len(diff) == 0:
            bad["texts identical"] += 1
            continue
        d = int(diff[0])
        if d < s0 or d + 1 > L:
            bad["window outside the branch part"] += 1
            continue
        if L / FPS > a.max_s:
            bad["longer than max_s"] += 1
            continue
        paths = {}
        for role, b in built.items():
            cid = f"{tid}_{kind}_{arm}_n{n}_{role}_k{b['k']}"
            words = pieces_to_words(b["text"].tolist(), 0, tok, TAG_IDS)
            ali = [[w[0], [snap(w[1][0]), snap(w[1][1])], "SPEAKER_MAIN"] for w in words]
            ev0, ev1 = b["tl"]["event_start"], b["tl"]["event_end"]
            js = {"alignments": ali, "own_text": {"from": 0, "tokens": [int(t) for t in b["text"]]}, "event": {"start": ev0, "end": ev1},
                  "dpo": {"tag_frame": d, "frames": a.frames, "variant": "ctx42_onpolicy", "role": "chosen" if role == "pos" else "rejected"},
                  "ctx42": {"tree": tid, "pair": kind, "arm": arm, "n": n, "k": b["k"], "spoke_after_event": b["tl"]["reward"]["spoke_after_event"], "spoke_words": groups[(arm, n)][b["k"]]["spoke_words"],
                            "snapshot_step": b["snap"], "rollouts": str(root), "leaf": sj.get("leaf"), "expect": sj.get("expect")}}
            wp = D / "data_stereo" / f"{cid}.wav"
            write_wav(wp, np.stack([b["moshi"], b["user"]], axis=1))
            wp.with_suffix(".json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
            paths[role] = str(wp)
        out_rows.append({"path": paths["pos"], "duration": round(L / FPS, 2), "pair_id": f"{tid}_{kind}_{arm}", "kind": f"ctx42_{'me' if arm == 'ctx_me' else 'other'}",
                         "script_id": tid, "n": n, "arm": arm, "tree_pair": kind, "neg": [paths["neg"]]})
    with open(D / "train_ctx42.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    summary["written"] = len(out_rows)
    summary["dropped_by_checks"] = dict(bad)
    summary["by_kind_arm"] = dict(Counter(f"{r['tree_pair']}|{r['arm']}" for r in out_rows))
    (D / "pairs_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if bad:
        print(f"== {sum(bad.values())} pairs failed a check: {dict(bad)}", flush=True)


if __name__ == "__main__":
    main()
