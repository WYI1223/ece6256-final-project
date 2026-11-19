#!/usr/bin/env python3
"""G0 of the gating test (design/dialogue_test.md section 18): can Moshi's streaming state be saved and restored so that a run
can be rolled back to the start of the event line and replayed without it (the online form of gating), and does that give
the same tokens as re-running the clip from the start with the event line silenced (the offline form G1 uses)?

Checks, in order (each prints PASS / FAIL; the exit code is 1 if any fails; report.md in --out):
  1. State round trip on a synthetic stream: feed 60 frames (a user line, then silence), snapshot before frame 25
     (run_moshi_offline.StreamSnapshot: every streaming state of LMGen + its model and of Mimi, copied in place, plus the
     RNG states), continue to the end recording tokens and output pcm, restore, replay the same frames: tokens identical step
     by step, pcm identical. Negative control: restore again and feed zeros instead: the tokens must differ somewhere
     (otherwise the comparison would prove nothing).
  2. TokenForcer alignment: a clip run plainly (branch A, the production runner) and run again forcing its own tokens during
     the event line must be identical (the forcer undoes the output delays of the codebooks; a wrong offset would overwrite
     sampled tokens with different ones and change the run).
  3. Rollback against re-run, per clip: with the production runner, A, B-ideal (--silence_event) and B-online (silenced and
     forced to A); then one run of A with a snapshot taken before the first event frame (scheduler deep-copied, recorded
     tokens kept), restored and replayed with the event silenced (B-ideal) and again with forcing (B-online). The rollback
     tokens must equal the re-run tokens step by step and the timelines must agree (event start / end, answer onset, length);
     the first frame where B differs from A must not lie before the event.
Usage (GPU, moshi-ft venv, about 5 min):
  python -I pace/scripts/g0_state_replay.py --data_root $W/data/synth/dlg_v1/default --out $W/runs/g0_state_replay \
      --clips int/1 int/2 st_related/1
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "pilot_R" / "scripts"))
import run_moshi_offline as R                         # noqa: E402
from dialogue_sched import DialogueScheduler, frame_db   # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def tokens_of(run_dir: Path) -> dict:
    z = np.load(run_dir / "tokens.npz")
    return {int(f): tuple(int(v) for v in t[:9]) for f, t in zip(z["frame"].tolist(), z["tokens"])}


def compare(a: dict, b: dict) -> dict:
    common = sorted(set(a) & set(b))
    eq = sum(a[f] == b[f] for f in common)
    first = next((f for f in common if a[f] != b[f]), None)
    return {"steps_a": len(a), "steps_b": len(b), "common": len(common), "equal": eq, "first_diff": first,
            "identical": first is None and len(a) == len(b) and len(common) == len(a)}


def fmt(c: dict) -> str:
    return (f"{c['steps_a']} / {c['steps_b']} steps, {c['equal']} / {c['common']} equal"
            + (", identical" if c["identical"] else f", first difference at frame {c['first_diff']}"))


def load_script(src: Path, sr: int, sphn):
    sj = json.loads((src / "script.json").read_text(encoding="utf-8"))

    def load(entry):
        pcm, _ = sphn.read(str(src / entry["file"]), sample_rate=sr)
        return pcm[0].astype(np.float32)

    lines = []
    if sj.get("instruction"):
        lines.append((sj["instruction"]["name"], sj["instruction"]["text"], load(sj["instruction"])))
    for e in sj["lines"]:
        lines.append((e["name"], e["text"], load(e)))
    event = (sj["event"]["name"], sj["event"]["text"], load(sj["event"])) if sj.get("event") else None
    rp = sj.get("reply") if event is not None else None
    reply = (rp["name"], rp["text"], load(rp), float(rp.get("delay_s", 1.0))) if rp else None
    proto = dict(sj.get("protocol", {}))
    kw = {k: proto[k] for k in R.PROTOCOL_KEYS if k in proto}
    return sj, lines, event, reply, kw


# ---------------------------------------------------------------------------------------------------- check 1
def test_roundtrip(args, sr, frame, mimi, lm_gen, sphn, src: Path, md: list) -> None:
    _, lines, _, _, _ = load_script(src, sr, sphn)
    q = lines[-1][2]
    n_frames, k = 60, 25
    x = np.concatenate([q, np.zeros(n_frames * frame, np.float32)])[: n_frames * frame]
    frames = [x[i * frame:(i + 1) * frame] for i in range(n_frames)]
    snap = R.StreamSnapshot(lm_gen, mimi)

    def steps(seq, start, toks, pcms, skip):
        for i, fr in zip(range(start, start + len(seq)), seq):
            codes = mimi.encode(torch.from_numpy(np.ascontiguousarray(fr)).to(args.device)[None, None])
            if skip:
                mimi.reset_streaming()
                skip -= 1
            tk = lm_gen.step(codes[:, :, 0:1])
            if tk is None:
                continue
            pcms.append(mimi.decode(tk[:, 1:]).float().cpu().numpy()[0, 0].copy())
            toks.append((i, tuple(int(v) for v in tk[0, :9, 0].cpu().numpy())))
        return skip

    with torch.no_grad():
        R.seed_all(args.seed)
        mimi.reset_streaming()
        lm_gen.reset_streaming()
        toks, pcms = [], []
        skip = steps(frames[:k], 0, toks, pcms, 1)
        info = snap.take()
        n_before = len(toks)
        steps(frames[k:], k, toks, pcms, skip)
        ref_t, ref_p = toks[n_before:], pcms[n_before:]
        snap.restore()
        t2, p2 = [], []
        steps(frames[k:], k, t2, p2, 0)
        snap.restore()
        t3, p3 = [], []
        steps([np.zeros(frame, np.float32)] * (n_frames - k), k, t3, p3, 0)
    same_t = ref_t == t2
    pcm_diff = max((float(np.abs(a - b).max()) for a, b in zip(ref_p, p2)), default=0.0) if len(ref_p) == len(p2) else float("inf")
    n_diff3 = sum(a != b for a, b in zip(ref_t, t3))
    check("1. state round trip: replayed tokens identical", same_t,
          f"snapshot of {info['tensors']} tensors ({info['mb']} MB) + {info['ints']} ints before frame {k}; {len(ref_t)} steps replayed")
    check("1. state round trip: replayed output pcm identical", pcm_diff == 0.0, f"max |diff| {pcm_diff:.3g}")
    check("1. negative control: zeros instead of the line change the tokens", n_diff3 > 0,
          f"{n_diff3} of {len(ref_t)} steps differ (first at frame {next((f for (f, a), (_, b) in zip(ref_t, t3) if a != b), None)})")
    md.append(f"| 1. round trip | frames {k}..{n_frames}, {info['tensors']} tensors / {info['mb']} MB / {info['ints']} ints | "
              f"tokens {'identical' if same_t else 'DIFFER'}, pcm max diff {pcm_diff:.3g}, control differs at {n_diff3} steps |")


# ---------------------------------------------------------------------------------------------------- rollback loop
def rollback_runs(src: Path, task: str, args, sr, frame, mimi, lm_gen, tok, sphn, forcer, variants) -> dict:
    """A with a snapshot before the first event frame, then per variant restore + replay with the event silenced
    ('ideal') or silenced and forced to A's tokens ('online'). Mirrors run_dialogue_clip's frame loop."""
    _, lines, event, reply, kw = load_script(src, sr, sphn)
    assert event is not None, "the clip has no event line"
    snap = R.StreamSnapshot(lm_gen, mimi)
    max_frames = int(args.max_clip_s * sr / frame)
    out: dict = {"timelines": {}}

    def loop(sched, toks, n_steps, skip, force, want_snapshot):
        info, saved = None, None
        with torch.no_grad():
            while True:
                if want_snapshot and not sched.finished and sched._cur() == ("play", event[0]) and sched.play_pos == 0:
                    info = snap.take()                                   # before the first event frame is fed
                    saved = (copy.deepcopy(sched), list(toks), n_steps, skip)
                    want_snapshot = False
                fr = sched.next_frame()
                if fr is None or sched.i >= max_frames:
                    break
                codes = mimi.encode(torch.from_numpy(fr).to(args.device)[None, None])
                if skip:
                    mimi.reset_streaming()
                    skip -= 1
                if force is not None:
                    kind, name = sched._cur()
                    force.frame = sched.i
                    force.active = kind == "play" and name == event[0]
                voiced, piece, edb = False, "", -120.0
                for c in range(codes.shape[-1]):
                    tk = lm_gen.step(codes[:, :, c:c + 1])
                    n_steps += 1
                    if tk is None:
                        continue
                    pcm_out = mimi.decode(tk[:, 1:]).float().cpu().numpy()[0, 0]
                    toks.append((sched.i, tuple(int(v) for v in tk[0, :9, 0].cpu().numpy())))
                    t_id = int(tk[0, 0, 0].item())
                    piece = tok.id_to_piece(t_id).replace("▁", " ") if t_id not in (0, 3) else ""
                    voiced = t_id not in (0, 3)
                    edb = frame_db(pcm_out)
                sched.observe(voiced, piece, edb)
        if force is not None:
            force.active = False
        return toks, info, saved

    R.seed_all(args.seed)
    mimi.reset_streaming()
    lm_gen.reset_streaming()
    sched = DialogueScheduler(lines, event, sr=sr, frame=frame, reply=reply, **kw)
    toks_a, info, saved = loop(sched, [], 0, 1, None, True)
    out["A"] = dict(toks_a)
    out["snapshot"] = info
    out["timelines"]["A"] = sched.timeline()
    if saved is None:
        out["error"] = "the event was never reached (no snapshot)"
        return out
    for variant in variants:
        snap.restore()
        sched2 = copy.deepcopy(saved[0])
        sched2.silence = {event[0]}
        force = None
        if variant == "online":
            forcer.rows = {f: np.asarray(t, np.int64) for f, t in toks_a}
            forcer.n_forced = forcer.missing = 0
            forcer.first = forcer.last = None
            force = forcer
        toks_b, _, _ = loop(sched2, list(saved[1]), saved[2], saved[3], force, False)
        out[variant] = dict(toks_b)
        out["timelines"][variant] = sched2.timeline()
        if variant == "online":
            out["forced_online"] = forcer.info()
    return out


def tl_key(tl: dict) -> tuple:
    return (tl.get("event_start"), tl.get("event_end"), tl.get("answer_onset"), tl.get("duration"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="DATA/<set>/<cond> with <arm>/<n>/script.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", nargs="+", default=["int/1", "int/2", "st_related/1"], help="<arm>/<n>")
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--max_clip_s", type=float, default=240.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import sphn
    from moshi.models import LMGen, loaders

    t0 = time.time()
    ckpt = loaders.CheckpointInfo.from_hf_repo(a.hf_repo)
    mimi = ckpt.get_mimi(device=a.device)
    tok = ckpt.get_text_tokenizer()
    lm = ckpt.get_moshi(device=a.device, dtype=torch.bfloat16)
    forcer = R.TokenForcer(lm)
    lm_gen = LMGen(lm, on_text_hook=forcer.text_hook, on_audio_hook=forcer.audio_hook, **ckpt.lm_gen_config)
    sr = mimi.sample_rate
    frame = int(sr / mimi.frame_rate)
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    with torch.no_grad():
        for _ in range(4):
            codes = mimi.encode(torch.zeros(1, 1, frame, device=a.device))
            for c in range(codes.shape[-1]):
                tk = lm_gen.step(codes[:, :, c:c + 1])
                if tk is not None:
                    mimi.decode(tk[:, 1:])
    torch.cuda.synchronize()
    print(f"[load] {a.hf_repo} in {time.time() - t0:.1f}s; delays {forcer.delays} (max {forcer.max_delay})", flush=True)
    md = ["# G0: state save / restore and rollback-replay against re-run", "",
          f"Model {a.hf_repo}, seed {a.seed}, data {a.data_root}, {time.strftime('%Y-%m-%d %H:%M')}.", "",
          "| check | setting | result |", "|---|---|---|"]

    base_args = dict(**{k: None for k in R.PROTOCOL_KEYS}, max_clip_s=a.max_clip_s, seed=a.seed, device=a.device,
                     hf_repo=a.hf_repo, lora_weight=None, silence_event=False, force_from=None, dump_frames="-13,25", dump_mode="tap")

    def prod(variant: str, task: str, cid: str, silence: bool, force_from: Path | None):
        args = argparse.Namespace(**base_args)
        args.silence_event = silence
        args.force_from = str(force_from) if force_from else None
        src = Path(a.data_root) / task / cid
        dst = out / variant / task / cid
        dst.mkdir(parents=True, exist_ok=True)
        tl = R.run_dialogue_clip(src, dst, task, args, sr, frame, mimi, lm_gen, tok, sphn, forcer=forcer if force_from else None)
        return tokens_of(dst), tl

    first = a.clips[0].split("/")
    test_roundtrip(a, sr, frame, mimi, lm_gen, sphn, Path(a.data_root) / first[0] / first[1], md)

    for clip in a.clips:
        task, cid = clip.split("/")
        t1 = time.time()
        tok_a, tl_a = prod("A", task, cid, False, None)
        tok_af, _ = prod("A_forced", task, cid, False, out / "A")
        tok_bi, tl_bi = prod("B_ideal", task, cid, True, None)
        tok_bo, tl_bo = prod("B_online", task, cid, True, out / "A")
        c_af = compare(tok_a, tok_af)
        check(f"2. {clip}: forcing A with its own tokens reproduces A", c_af["identical"], fmt(c_af))
        ev0 = int(round(tl_a["event_start"] / (frame / sr))) if tl_a.get("event_start") is not None else None
        c_ai = compare(tok_a, tok_bi)
        prefix_ok = ev0 is not None and (c_ai["first_diff"] is None or c_ai["first_diff"] >= ev0)
        check(f"3. {clip}: B-ideal differs from A only from the event on", prefix_ok,
              f"event frame {ev0}, {fmt(c_ai)}; B-ideal event {tl_bi.get('event_start')}-{tl_bi.get('event_end')} s, "
              f"A {tl_a.get('event_start')}-{tl_a.get('event_end')} s, silenced {tl_bi.get('event_silenced')}")
        rb = rollback_runs(Path(a.data_root) / task / cid, task, a, sr, frame, mimi, lm_gen, tok, sphn, forcer, ["ideal", "online"])
        if "error" in rb:
            check(f"3. {clip}: rollback run", False, rb["error"])
            continue
        c_a = compare(tok_a, rb["A"])
        c_i = compare(tok_bi, rb["ideal"])
        c_o = compare(tok_bo, rb["online"])
        tl_ok_i = tl_key(tl_bi) == tl_key(rb["timelines"]["ideal"])
        tl_ok_o = tl_key(tl_bo) == tl_key(rb["timelines"]["online"])
        check(f"3. {clip}: the test loop's A equals the production runner's A", c_a["identical"], fmt(c_a))
        check(f"3. {clip}: rollback B-ideal equals re-run B-ideal", c_i["identical"] and tl_ok_i,
              fmt(c_i) + f"; timelines {'agree' if tl_ok_i else 'DIFFER: ' + str(tl_key(tl_bi)) + ' vs ' + str(tl_key(rb['timelines']['ideal']))}")
        check(f"3. {clip}: rollback B-online equals re-run B-online", c_o["identical"] and tl_ok_o,
              fmt(c_o) + f"; timelines {'agree' if tl_ok_o else 'DIFFER'}; forced {tl_bo['forced']['forced_steps']} steps (re-run) / "
              f"{rb['forced_online']['forced_steps']} (rollback), missing {tl_bo['forced']['missing_values']}")
        c_io = compare(tok_bi, tok_bo)
        md.append(f"| 2. alignment | {clip} | {fmt(c_af)} |")
        md.append(f"| 3. rollback vs re-run | {clip}: A | {fmt(c_a)} |")
        md.append(f"| 3. rollback vs re-run | {clip}: B-ideal | {fmt(c_i)}; timelines {'agree' if tl_ok_i else 'differ'} |")
        md.append(f"| 3. rollback vs re-run | {clip}: B-online | {fmt(c_o)}; timelines {'agree' if tl_ok_o else 'differ'}; "
                  f"forced {tl_bo['forced']['forced_steps']} steps |")
        md.append(f"| B-ideal vs A | {clip} | event frame {ev0}, {fmt(c_ai)} |")
        md.append(f"| B-ideal vs B-online | {clip} | {fmt(c_io)} |")
        print(f"[{clip}] done in {time.time() - t1:.0f}s; snapshot {rb['snapshot']}", flush=True)

    n_fail = sum(not ok for _, ok, _ in RESULTS)
    md += ["", f"**{len(RESULTS) - n_fail} / {len(RESULTS)} checks passed.**", "", "Checks:", ""]
    md += [f"- {'PASS' if ok else 'FAIL'} {n}" + (f": {d}" if d else "") for n, ok, d in RESULTS]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"== {len(RESULTS) - n_fail} / {len(RESULTS)} passed; report {out / 'report.md'}; {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
