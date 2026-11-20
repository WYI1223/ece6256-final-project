#!/usr/bin/env python3
"""Smoke of the steering intervention in dialogue mode (design/dialogue_test.md section 21, kanban P14), a few clips, one GPU:
  (a) with the Steer hook installed and alpha = 0 the tokens equal the plain run's (the reference tokens.npz of gateA);
  (b) with alpha != 0 the tokens are identical before the event line's first frame and diverge inside the window;
  (c) the norm of the layer-16 hidden state over the window (from the alpha = 0 pass's tap) against the norm of the added vector
      (|alpha| x gap), so the shift can be judged against the activation it is added to.
Usage (GPU, moshi-ft venv):
  python -I pace/scripts/b4_steer_smoke.py --data_root $W/data/synth/dlg_v1/default --ref $W/data/b4_ref --out $W/runs/b4_steer_smoke \
      --steer_dir $W/pace/results/steer/moshi_L16_probe_dlg_v1.npy --alphas -4 4 --clips int/1 int/2 st_related/1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "pilot_R" / "scripts"))
import run_moshi_offline as R   # noqa: E402

RESULTS: list = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def tokens_of(d: Path) -> dict:
    z = np.load(d / "tokens.npz")
    return {int(f): tuple(int(v) for v in t[:9]) for f, t in zip(z["frame"].tolist(), z["tokens"])}


def compare(a: dict, b: dict):
    common = sorted(set(a) & set(b))
    first = next((f for f in common if a[f] != b[f]), None)
    return {"n": len(common), "equal": sum(a[f] == b[f] for f in common), "first_diff": first, "identical": first is None and len(a) == len(b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ref", required=True, help="<arm>/<n>/tokens.npz of the plain run (gateA)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steer_dir", required=True)
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--tail", type=int, default=13)
    ap.add_argument("--alphas", nargs="+", type=float, default=[-4.0, 4.0])
    ap.add_argument("--clips", nargs="+", default=["int/1", "int/2", "st_related/1"])
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=4242)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import sphn
    from moshi.models import LMGen, loaders

    side = json.loads(Path(a.steer_dir).with_suffix(".json").read_text(encoding="utf-8"))
    gap = float(side["gap"])
    direction = np.load(a.steer_dir)
    t0 = time.time()
    ckpt = loaders.CheckpointInfo.from_hf_repo(a.hf_repo)
    mimi = ckpt.get_mimi(device=a.device)
    tok = ckpt.get_text_tokenizer()
    lm = ckpt.get_moshi(device=a.device, dtype=torch.bfloat16)
    lm_gen = LMGen(lm, **ckpt.lm_gen_config)
    sr = mimi.sample_rate
    frame = int(sr / mimi.frame_rate)
    steer = R.Steer(lm, a.layer, direction)                      # before the warmup: inside the CUDA graph
    tap = R.HiddenTap(lm, str(a.layer))                          # registered after the steer hook: it sees the shifted output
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
    delta = steer.check(lm, lm_gen)
    check("steer hook reaches the text logits after graph capture", delta > 0, f"probe shift of 10 raw units moves the logits by up to {delta:.3f}")
    check("tap buffer changes between steps", tap.check(lm_gen, mimi, frame, a.device))
    print(f"[load] {time.time() - t0:.1f}s; gap {gap:.4f}; direction norm {np.linalg.norm(direction):.4f}", flush=True)
    md = [f"# B4 steering smoke: layer {a.layer}, direction {Path(a.steer_dir).name}, gap {gap:.4f}, tail {a.tail} frames", "",
          "| clip | event frames | window | mean ||h16|| in window | added norm (alpha = -4) | ratio | alpha 0 vs gateA | alpha -4 first diff | alpha +4 first diff |", "|---|---|---|---|---|---|---|---|---|"]
    base_args = dict(**{k: None for k in R.PROTOCOL_KEYS}, max_clip_s=240.0, seed=a.seed, device=a.device, hf_repo=a.hf_repo, lora_weight=None,
                     silence_event=False, force_from=None, dump_frames="-13,25", dump_mode="tap", tag_at=0)

    for clip in a.clips:
        task, cid = clip.split("/")
        src = Path(a.data_root) / task / cid
        runs = {}
        for alpha in [0.0] + list(a.alphas):
            args = argparse.Namespace(**base_args)
            dst = out / f"alpha_{alpha:+g}" / task / cid
            dst.mkdir(parents=True, exist_ok=True)
            npz = (out / f"alpha_{alpha:+g}" / "hidden" / task / f"{cid}.npz") if alpha == 0.0 else None
            tl = R.run_dialogue_clip(src, dst, task, args, sr, frame, mimi, lm_gen, tok, sphn, dump=tap if alpha == 0.0 else None, npz=npz,
                                     steer=steer, steer_value=alpha * gap, steer_tail=a.tail)
            runs[alpha] = (tokens_of(dst), tl)
        tok0, tl0 = runs[0.0]
        ref = tokens_of(Path(a.ref) / task / cid)
        c_ref = compare(tok0, ref)
        check(f"{clip}: alpha 0 through the steer path equals gateA", c_ref["identical"], f"{c_ref['equal']} / {c_ref['n']} equal" + ("" if c_ref["identical"] else f", first diff frame {c_ref['first_diff']}"))
        w0, w1 = tl0["steer"]["window_frames"]
        z = np.load(out / "alpha_+0" / "hidden" / task / f"{cid}.npz")
        m = (z["frame"] >= w0) & (z["frame"] < w1)
        hn = float(np.linalg.norm(z[f"layer_{a.layer}"].astype(np.float32)[m], axis=1).mean()) if m.any() else float("nan")
        added = 4.0 * gap
        check(f"{clip}: added vector at |alpha| = 4 is under half the hidden norm", added < 0.5 * hn, f"||h16|| mean {hn:.3f} over {int(m.sum())} window steps, added {added:.3f} ({added / hn * 100:.0f}%)")
        diffs = {}
        for alpha in a.alphas:
            c = compare(tok0, runs[alpha][0])
            fd = c["first_diff"]
            ok = fd is not None and fd >= w0
            check(f"{clip}: alpha {alpha:+g} identical before the window and different inside", ok,
                  f"first difference at frame {fd} (window starts {w0}, ends {w1}); {c['equal']} / {c['n']} steps equal; steered {runs[alpha][1]['steer']['steps']} steps")
            diffs[alpha] = fd
        md.append(f"| {clip} | {tl0.get('event_start')}–{tl0.get('event_end')} s | [{w0}, {w1}) | {hn:.3f} | {added:.3f} | {added / hn * 100:.0f}% | "
                  f"{'identical' if c_ref['identical'] else 'DIFFER'} | {diffs.get(-4.0, diffs.get(a.alphas[0]))} | {diffs.get(4.0, '–')} |")
        print(f"[{clip}] texts: a0 {''.join(json.loads((out / 'alpha_+0' / task / cid / 'output_text.json').read_text()))[-120:]!r}", flush=True)
        for alpha in a.alphas:
            print(f"        a{alpha:+g} {''.join(json.loads((out / f'alpha_{alpha:+g}' / task / cid / 'output_text.json').read_text()))[-120:]!r}", flush=True)
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    md += ["", f"**{len(RESULTS) - n_fail} / {len(RESULTS)} checks passed.**", ""] + [f"- {'PASS' if ok else 'FAIL'} {n}: {d}" for n, ok, d in RESULTS]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"== {len(RESULTS) - n_fail} / {len(RESULTS)} passed; {out / 'report.md'}; {time.time() - t0:.0f}s", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
