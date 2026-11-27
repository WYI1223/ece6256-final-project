#!/usr/bin/env python3
"""Design 42.1: the model talks freely through a clip of the 85-pair protocol (tree clips of synth/scripts/render_tree_protocol.py,
scheduler pilot_R/scripts/tree_sched.py; or 85-pair-style clips, the parent's "ambiguity" mode), and at the frame the last line (the
event) starts, its streaming state is saved and K continuations are sampled from it, each to the end of the clip (the event + the
10 s tail). Everything before the event is the model's own: greeting, answers, any tags it samples, and the timing of the user's
lines, which follow its own silences as in the test.

  --k 0       a plain run (no snapshot): the dev probe of 42.3 item 1
  --k K       K continuations from the snapshot (seeds --seed * 1000 + k); the prefix is run once per clip with --seed

Per clip <out>/<arm>/<n>/:
  prefix.npz      steps [S] (the step index that returned the row), tokens [S, 9] (text token + Moshi's 8 audio codebooks, as
                  run_moshi_offline.py's tokens.npz), for the steps before the snapshot (k 0: the whole run)
  branch_<k>.npz  the same for the steps from the snapshot on (absent with --k 0)
  timeline_<k>.json / timeline.json (k 0)   the scheduler's timeline of the whole clip along that branch, plus "reward"
  script.json     copied
<out>/rollouts.jsonl: one row per (clip, branch): ids, spoke_after_event (>= 0.5 s of voiced text stream in [event end, + 10 s],
  pace/scripts/dialogue_checks.py's rule), speech seconds, the first sampled tag after the event's end, flags, event trigger.
Token / time convention (run_moshi_offline.py): the row returned at step i is content frame i - 1 (text sampled at step i - 1); the user
frame i is fed at step i. No audio is decoded or stored here; pace/scripts/ctx_branch_pairs.py decodes the codes it needs.

  python -I pace/scripts/ctx_branch_rollouts.py --data_root <clips>/train --out <dir> --k 4 --lora_weight ... --config_path ...
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "pilot_R" / "scripts"))
from run_moshi_offline import PROTOCOL_KEYS, StreamSnapshot, seed_all  # noqa: E402
from dialogue_sched import DialogueScheduler  # noqa: E402
from tree_sched import TreeScheduler  # noqa: E402

TAGS = {1019: "me", 850: "other", 1443: "next_me"}
TAG_ID = {"me": 1019, "other": 850, "next_me": 1443}
NEXT_ME_KEYS = ("L3_0", "L3_1", "L6_2")       # synth/scripts/make_state_tags.py's rule (reworded keys end in "f")


class DaggerForcer:
    """Design 42b collection (--dagger): the planned tag of a content frame (= the text token sampled at that step) is written over the
    sampled token. Line tags: only when the plan's beta draw said so and the sampled token is PAD / EPAD or a tag token (the model was
    not speaking a word; its own tag there is replaced by the right one);
    the last line's tag: always. Every planned frame records what the model sampled there and whether the tag was written."""

    def __init__(self):
        self.frame = -1
        self.plan = {}

    def begin(self):
        self.plan = {}

    def hook(self, text_token: torch.Tensor) -> None:
        p = self.plan.get(self.frame)
        if p is None or "sampled" in p:
            return
        t = int(text_token.reshape(-1)[0].item())
        p["sampled"] = t
        p["applied"] = bool(p["force"] and (p["always"] or t in (0, 3) or t in TAGS))   # never over a word; over PAD / EPAD or its own tag
        if p["applied"]:
            text_token.fill_(int(p["token"]))


def audible_end_samples(a: np.ndarray, sr: int, rel_db: float = -30.0, pad_s: float = 0.08) -> int:
    """render_set.trim_silence's end point at -30 dB (the trim build_tree_samples.py gives every line of the tree samples)."""
    n = int(0.01 * sr)
    fr = a[: len(a) // n * n].reshape(-1, n)
    if not len(fr):
        return len(a)
    e = (fr ** 2).mean(1)
    idx = np.where(e > e.max() * 10 ** (rel_db / 10))[0]
    if not len(idx):
        return len(a)
    return min(len(a), (int(idx[-1]) + 1) * n + int(pad_s * sr))


def state_tag(item: dict) -> str:
    return "next_me" if item["name"].rstrip("f") in NEXT_ME_KEYS else (item.get("tag") or "other")


def overlap(spans, a, b):
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in spans)


def load_sched(src: Path, sr: int, frame: int, sphn):
    sj = json.loads((src / "script.json").read_text(encoding="utf-8"))
    proto = dict(sj.get("protocol", {}))

    def load(entry):
        pcm, _ = sphn.read(str(src / entry["file"]), sample_rate=sr)
        return pcm[0].astype(np.float32)

    event = (sj["event"]["name"], sj["event"]["text"], load(sj["event"]))
    common = {k: proto[k] for k in PROTOCOL_KEYS if k in proto}
    common.update({k: proto[k] for k in ("quiet_s", "quiet_cap_s") if k in proto})
    if proto.get("mode") == "tree":
        items = [(e["who"], e["name"], e["text"], load(e)) for e in sj["items"]]
        return sj, TreeScheduler(items, event, delay_s=float(proto.get("delay_s", 1.0)), sr=sr, frame=frame, **common)
    lines = [(e["name"], e["text"], load(e)) for e in sj["lines"]]
    rp = sj.get("reply")
    reply = (rp["name"], rp["text"], load(rp), float(rp.get("delay_s", 1.0))) if rp else None
    return sj, DialogueScheduler(lines, event, sr=sr, frame=frame, reply=reply, mode=proto.get("mode", "ambiguity"), **common)


def word_spans(steps, tokens, fs: float, merge_s: float = 0.3):
    """The scheduler's voiced spans (dialogue_sched._spans: per step, merged across gaps <= merge_s) but from word tokens only: a step whose
    returned text token is PAD / EPAD or one of the tag tokens is not voiced. 42.1 (fixed after the smoke, before any training): the
    rollout reward must not count tag tokens as speech (the smoke showed runs of sampled tags such as "South South South")."""
    flags = {}
    for s_, row in zip(steps, tokens):
        t = int(row[0])
        flags[int(s_)] = flags.get(int(s_), False) or (t not in (0, 3) and t not in TAGS)
    if not flags:
        return []
    n = max(flags) + 1
    v = [flags.get(k, False) for k in range(n)]
    spans, start, last = [], None, None
    for k, on in enumerate(v):
        if on:
            if start is None:
                start = k
            elif (k - last - 1) * fs > merge_s:
                spans.append([start, last + 1])
                start = k
            last = k
    if start is not None:
        spans.append([start, last + 1])
    return [(a * fs, b * fs) for a, b in spans]


def spoke_words(steps, tokens, tl: dict) -> tuple:
    ev1 = tl.get("event_end")
    if ev1 is None:
        return None, None
    sp = round(overlap(word_spans(steps, tokens, tl["frame_s"]), ev1, ev1 + 10.0), 2)
    return sp, int(sp >= 0.5)


def reward_row(tl: dict, toks: list) -> dict:
    """spoke_after_event as dialogue_checks.py computes it, plus the first sampled tag after the event end (content frames)."""
    spans = [tuple(x) for x in (tl.get("model_voiced_spans") or [])]
    ev0, ev1 = tl.get("event_start"), tl.get("event_end")
    sp = round(overlap(spans, ev1, ev1 + 10.0), 2) if ev1 is not None else None
    fs = tl["frame_s"]
    first_tag = ""
    if ev1 is not None:
        f1 = int(round(ev1 / fs))
        for step, row in toks:
            c = step - 1
            if c >= f1 and int(row[0]) in TAGS:
                first_tag = TAGS[int(row[0])]
                break
    tail_full = bool(tl.get("finished"))
    ws, wspoke = spoke_words([s_ for s_, _ in toks], [r for _, r in toks], tl)
    return {"speech_after_event_10s": sp, "spoke_after_event": int(sp is not None and sp >= 0.5), "first_tag_after_event": first_tag,
            "word_speech_after_event_10s": ws, "spoke_words": wspoke,
            "tail_full": int(tail_full), "event_start": ev0, "event_end": ev1, "event_trigger": tl.get("event_trigger"),
            "flags": sorted(k for k, v in (tl.get("flags") or {}).items() if v is True)}


def user_audio_from_timeline(src: Path, sj: dict, tl: dict, sr: int, frame: int, sphn) -> np.ndarray:
    """The user channel as the scheduler fed it, rebuilt from the timeline's play segments (checked against the run in --check_user)."""
    files = {e["name"]: e["file"] for e in (sj.get("items") or sj.get("lines") or [])}
    files[sj["event"]["name"]] = sj["event"]["file"]
    if sj.get("reply"):
        files[sj["reply"]["name"]] = sj["reply"]["file"]
    n = int(round(tl["duration"] / tl["frame_s"]))
    out = np.zeros(n * frame, np.float32)
    for s in tl["segments"]:
        if s["kind"] != "play":
            continue
        pcm, _ = sphn.read(str(src / files[s["name"]]), sample_rate=sr)
        a = pcm[0].astype(np.float32)
        f0 = int(round(s["start"] / tl["frame_s"]))
        m = int(np.ceil(len(a) / frame)) * frame
        seg = np.zeros(m, np.float32)
        seg[: len(a)] = a
        out[f0 * frame: f0 * frame + m] = seg[: max(0, min(m, len(out) - f0 * frame))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True, help="dir with <arm>/<n>/script.json")
    ap.add_argument("--arms", nargs="+", default=["ctx_me", "ctx_other"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--lora_weight", default=None)
    ap.add_argument("--config_path", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ns", default=None, help="file with the clip numbers n to run (one per line); default all")
    ap.add_argument("--shard", default="0/1", help="i/m: run the clips whose n mod m == i")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_clip_s", type=float, default=120.0)
    ap.add_argument("--check_user", type=int, default=3, help="for the first N clips, assert the rebuilt user channel equals the fed one")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dagger", action="store_true", help="design 42b collection (needs --k 0): correct tags written at the line ends with probability --beta, always after the last line")
    ap.add_argument("--beta", type=float, default=0.5)
    args = ap.parse_args()
    if args.dagger and args.k != 0:
        raise SystemExit("--dagger runs plain (--k 0)")
    if (args.lora_weight is None) != (args.config_path is None):
        raise SystemExit("--lora_weight and --config_path go together")
    import sphn
    from moshi.models import LMGen, loaders

    t0 = time.time()
    ckpt = loaders.CheckpointInfo.from_hf_repo(args.hf_repo, config_path=args.config_path, lora_weights=args.lora_weight)
    mimi = ckpt.get_mimi(device=args.device)
    tok = ckpt.get_text_tokenizer()
    lm = ckpt.get_moshi(device=args.device, dtype=torch.bfloat16, fuse_lora=args.lora_weight is not None)
    forcer = DaggerForcer() if args.dagger else None
    lm_gen = LMGen(lm, on_text_hook=forcer.hook if forcer else None, **ckpt.lm_gen_config)
    sr = mimi.sample_rate
    frame = int(sr / mimi.frame_rate)
    dep_q = lm.dep_q
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    with torch.no_grad():
        for _ in range(4):
            codes = mimi.encode(torch.zeros(1, 1, frame, device=args.device))
            for c in range(codes.shape[-1]):
                tk = lm_gen.step(codes[:, :, c:c + 1])
    torch.cuda.synchronize()
    print(f"[load] {args.hf_repo} {'+ LoRA ' + args.lora_weight if args.lora_weight else '(base)'} in {time.time() - t0:.0f} s; K {args.k}", flush=True)
    snap = StreamSnapshot(lm_gen, mimi)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "rollouts.jsonl", "a", encoding="utf-8")
    keep_ns = {l.strip() for l in open(args.ns, encoding="utf-8") if l.strip()} if args.ns else None
    si, sm = (int(v) for v in args.shard.split("/"))
    max_frames = int(args.max_clip_s * sr / frame)
    checked = done = 0
    for arm in args.arms:
        ids = sorted([p.name for p in (Path(args.data_root) / arm).iterdir() if p.is_dir()], key=lambda s: int(s) if s.isdigit() else s)
        ids = [i for i in ids if (keep_ns is None or i in keep_ns) and (int(i) % sm == si if i.isdigit() else True)]
        if args.limit:
            ids = ids[: args.limit]
        for cid in ids:
            src = Path(args.data_root) / arm / cid
            dst = out / arm / cid
            last = dst / ("timeline.json" if args.k == 0 else f"timeline_{args.k - 1}.json")
            if last.exists() and not args.overwrite:
                continue
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "script.json").write_text((src / "script.json").read_text(encoding="utf-8"), encoding="utf-8")
            sj, sched = load_sched(src, sr, frame, sphn)
            ev_name = sj["event"]["name"]
            ts = time.time()
            hsh = int(hashlib.sha1(f"{arm}|{cid}".encode()).hexdigest()[:6], 16)
            dagger_lines, planned = {}, set()
            if forcer is not None:
                forcer.begin()
                for it in sj.get("items") or []:
                    if it["who"] in ("user", "other"):
                        draw = random.Random(f"{arm}|{cid}|{it['name']}|{args.seed}").random()
                        want = state_tag(it)
                        dagger_lines[it["name"]] = {"name": it["name"], "want": want, "token": TAG_ID[want], "force": draw < args.beta, "always": False,
                                                    "draw": round(draw, 4), "audible_end": audible_end_samples(sched.audio[it["name"]], sr)}
                want_ev = "me" if arm == "ctx_me" else "other"
                dagger_lines[ev_name] = {"name": ev_name, "want": want_ev, "token": TAG_ID[want_ev], "force": True, "always": True, "draw": None,
                                         "audible_end": audible_end_samples(sched.audio[ev_name], sr)}
            with torch.no_grad():
                mimi.reset_streaming()
                lm_gen.reset_streaming()
                seed_all(args.seed)
                skip = 1
                toks = []

                def run_until(sched, toks, stop_at_event: bool):
                    nonlocal skip
                    while True:
                        if stop_at_event and not sched.finished and sched._cur() == ("play", ev_name) and sched.play_pos == 0:
                            return "event"
                        fr = sched.next_frame()
                        if fr is None or sched.i >= max_frames:
                            return "end"
                        codes = mimi.encode(torch.from_numpy(fr).to(args.device)[None, None])
                        if skip:
                            mimi.reset_streaming()
                            skip -= 1
                        voiced, piece = False, ""
                        if forcer is not None:
                            forcer.frame = sched.i
                        for c in range(codes.shape[-1]):
                            tk = lm_gen.step(codes[:, :, c:c + 1])
                            if tk is None:
                                continue
                            row = np.asarray(tk[0, : 1 + dep_q, 0].cpu().numpy(), np.int32)
                            toks.append((sched.i, row))
                            t_id = int(row[0])
                            piece = tok.id_to_piece(t_id).replace("▁", " ") if t_id not in (0, 3) else ""
                            voiced = t_id not in (0, 3)
                        sched.observe(voiced, piece, -120.0)
                        if forcer is not None and len(sched.segments) >= 2:
                            prev_ = sched.segments[-2]
                            if prev_["kind"] == "play" and prev_["end"] == sched.i and prev_["name"] in dagger_lines and prev_["name"] not in planned:
                                # the line just ended: its tag goes on the content frame of the line's end (offset 0), where this model
                                # samples its own tags in this protocol (42b smoke: offset 0 is the mode, -1 to -3 the rest)
                                planned.add(prev_["name"])
                                forcer.plan[sched.i] = dict(dagger_lines[prev_["name"]], frame=sched.i, line_start=prev_["start"])

                def save(name, rows):
                    np.savez_compressed(dst / name, steps=np.asarray([s for s, _ in rows], np.int32),
                                        tokens=np.stack([r for _, r in rows]) if rows else np.zeros((0, 1 + dep_q), np.int32))

                if args.k == 0:
                    run_until(sched, toks, False)
                    tl = sched.timeline()
                    rw = reward_row(tl, toks)
                    tl.update({"script_id": sj.get("script_id"), "n": sj.get("n"), "arm": arm, "cond": sj.get("cond"), "seed": args.seed,
                               "model": args.hf_repo + (" + LoRA " + args.lora_weight if args.lora_weight else ""), "reward": rw, "branch": None})
                    if forcer is not None:
                        tl["dagger"] = {"beta": args.beta, "tags": sorted(forcer.plan.values(), key=lambda d: d["frame"])}
                    save("prefix.npz", toks)
                    (dst / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1), encoding="utf-8")
                    branches = [(None, tl, rw)]
                else:
                    stop = run_until(sched, toks, True)
                    if stop != "event":
                        print(f"[{arm}/{cid}] never reached the event ({stop}); skipped", flush=True)
                        continue
                    info = snap.take()
                    sched0, toks0, skip0 = copy.deepcopy(sched), list(toks), skip
                    save("prefix.npz", toks0)
                    branches = []
                    for k in range(args.k):
                        if k:
                            snap.restore()
                        sch, tk_k = copy.deepcopy(sched0), list(toks0)
                        skip = skip0
                        seed_all(args.seed * 1000 + k + hsh)
                        run_until(sch, tk_k, False)
                        tl = sch.timeline()
                        rw = reward_row(tl, tk_k)
                        tl.update({"script_id": sj.get("script_id"), "n": sj.get("n"), "arm": arm, "cond": sj.get("cond"), "seed": args.seed,
                                   "branch_seed": args.seed * 1000 + k + hsh, "model": args.hf_repo + (" + LoRA " + args.lora_weight if args.lora_weight else ""),
                                   "reward": rw, "branch": k, "snapshot_step": int(sched0.i), "snapshot_mb": info["mb"], "prefix_rows": len(toks0)})
                        save(f"branch_{k}.npz", tk_k[len(toks0):])
                        (dst / f"timeline_{k}.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1), encoding="utf-8")
                        branches.append((k, tl, rw))
                        if checked < args.check_user:
                            ua = user_audio_from_timeline(src, sj, tl, sr, frame, sphn)
                            fed = sch.user_audio()
                            assert len(ua) == len(fed) and np.allclose(ua, fed, atol=1e-6), (arm, cid, k, len(ua), len(fed), float(np.abs(ua[:len(fed)] - fed[:len(ua)]).max()))
                    checked += 1
            for k, tl, rw in branches:
                row = {"arm": arm, "n": cid, "script_id": sj.get("script_id"), "tree_pair": sj.get("tree_pair"), "leaf": sj.get("leaf"), "expect": sj.get("expect"),
                       "k": k, **rw, "duration": tl.get("duration")}
                log.write(json.dumps(row) + "\n")
            log.flush()
            done += 1
            sp = [r["spoke_after_event"] for _, _, r in branches]
            print(f"[{arm}/{cid}] {sj.get('script_id')} {sj.get('leaf')}: {len(branches)} run(s), spoke {sp}, {time.time() - ts:.1f} s", flush=True)
    log.close()
    print(f"== done: {done} clips in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
