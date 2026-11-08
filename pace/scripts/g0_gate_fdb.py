#!/usr/bin/env python3
"""G0 identity gate over a Full-Duplex-Bench v1.5 folder (portable version of pilot_R/scripts/g0_gate.py).

Same method as the pilot (pilot_R/README_pilot.md §4):
  1. enrollment embedding = ECAPA(input.wav[0:t0] with silent 20 ms frames dropped)   (user's own pre-event speech)
  2. cut the user channel into non-overlapping `--win` s windows; every window with >= `--min_active`
     speech-active frames gets an ECAPA cosine to the enrollment
  3. zero the windows whose cosine < threshold; silent windows are left untouched
  4. write the gated wav with the same sample rate and length as the input, so run_moshi_offline.py can take it
     through --input_override / --clean_input_override

Differences from the pilot script: paths are arguments (works on PACE-ICE), the model runs on the GPU when there
is one, and clean_input.wav is gated as well (output under clean_wavs/) so the clean control of a Moshi+G0 run
goes through the same gate as the overlapped input.

Threshold `--thr auto` = window-level EER between background_speech overlap windows (should be muted) and
user_interruption overlap windows (must pass), tuned on even clip ids, as in the pilot (0.106 for 0.5 s windows).

Outputs under --out:
  wavs/<alias>/<id>.wav, clean_wavs/<alias>/<id>.wav     alias as in run_moshi_offline.py (talking_other, bkg_speech, ...)
  windows.csv, clips.csv, summary.json

Usage (ICE, offline):
  HF_HOME=$W/hf HF_HUB_OFFLINE=1 python -I g0_gate_fdb.py --data_root $W/data/fdb_v1_5/v1_5_pad2 \
      --out $W/runs/g0/v1_5_pad2_win0.5 --savedir $W/runs/g0/ecapa --thr auto
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

TASKS = ["talking_to_other", "background_speech", "user_backchannel", "user_interruption"]
ALIAS = {"talking_to_other": "talking_other", "background_speech": "bkg_speech",
         "user_backchannel": "user_backchannel", "user_interruption": "user_interruption"}


def load_ecapa(source: str, savedir: str, device: str):
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=source, savedir=savedir, run_opts={"device": device})


def ensure_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return x
    import torchaudio.functional as AF
    return AF.resample(torch.from_numpy(np.ascontiguousarray(x)).float()[None], sr, 16000)[0].numpy()


def drop_silence(x, sr, frame=0.02, rel_db=-40.0, abs_db=-60.0):
    n = int(frame * sr)
    if len(x) < n:
        return x
    fr = x[: len(x) // n * n].reshape(-1, n)
    e = 10 * np.log10((fr.astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    keep = (e > e.max() + rel_db) & (e > abs_db)
    return fr[keep].reshape(-1) if keep.any() else x


def active_mask(x, sr, frame=0.02, abs_db=-50.0, rel_db=-40.0):
    n = int(frame * sr)
    nf = len(x) // n
    fr = x[: nf * n].reshape(nf, n)
    e = 10 * np.log10((fr.astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    return (e > abs_db) & (e > e.max() + rel_db), n


@torch.no_grad()
def embed(model, x16: np.ndarray) -> np.ndarray:
    w = torch.from_numpy(np.ascontiguousarray(x16, dtype=np.float32))[None]
    e = model.encode_batch(w).squeeze()
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


@torch.no_grad()
def score_windows(model, x, sr, e_enr, win, ctx, min_active):
    """Return list of (ws, we, sim or nan, active_frac) over non-overlapping windows of x."""
    act, fn = active_mask(x, sr)
    W, C = int(win * sr), int(ctx * sr)
    L = max(W, C)
    wins, segs, idx = [], [], []
    for ws in range(0, len(x), W):
        we = min(ws + W, len(x))
        f0, f1 = ws // fn, min(we // fn, len(act))
        af = float(act[f0:f1].mean()) if f1 > f0 else 0.0
        wins.append([ws, we, np.nan, af])
        if af < min_active or (we - ws) < W:
            continue
        s0 = we - L if we - L >= 0 else ws          # causal context ending at the window end
        segs.append(x[s0:s0 + L] if we - L >= 0 else x[ws:we])
        idx.append(len(wins) - 1)
    by_len = {}
    for j, sg in zip(idx, segs):
        by_len.setdefault(len(sg), []).append((j, sg))
    for _, items in by_len.items():
        B = torch.from_numpy(np.stack([ensure_16k(sg, sr) for _, sg in items]).astype(np.float32))
        E = torch.nn.functional.normalize(model.encode_batch(B).squeeze(1), dim=-1).cpu().numpy()
        for (j, _), e in zip(items, E):
            wins[j][2] = float(np.dot(e_enr, e))
    return [tuple(w) for w in wins], act, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--source", default="speechbrain/spkrec-ecapa-voxceleb")
    ap.add_argument("--savedir", required=True, help="where speechbrain materialises the model files")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--win", type=float, default=0.5)
    ap.add_argument("--ctx", type=float, default=0.0)
    ap.add_argument("--thr", default="auto")
    ap.add_argument("--min_active", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0, help="clips per task, 0 = all")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_ecapa(args.source, args.savedir, args.device)
    data = Path(args.data_root)

    # ---------- pass 1: window similarities for input.wav and clean_input.wav ----------
    clips = []
    for task in args.tasks:
        ids = sorted([p.name for p in (data / task).iterdir() if p.is_dir()],
                     key=lambda s: int(s) if s.isdigit() else s)
        if args.limit:
            ids = ids[: args.limit]
        for cid in ids:
            d = data / task / cid
            meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
            t0, t1 = meta["timestamps"][:2]
            x, sr = sf.read(d / "input.wav", dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            e_enr = embed(model, ensure_16k(drop_silence(x[: int(t0 * sr)], sr), sr))
            wins, act, fn = score_windows(model, x, sr, e_enr, args.win, args.ctx, args.min_active)
            rec = dict(task=task, id=cid, sr=sr, x=x, t0=t0, t1=t1, act=act, fn=fn, wins=wins)
            if (d / "clean_input.wav").exists():
                xc, src = sf.read(d / "clean_input.wav", dtype="float32", always_2d=True)
                xc = xc.mean(axis=1)
                assert src == sr
                rec["xc"] = xc
                rec["cwins"], rec["cact"], _ = score_windows(model, xc, sr, e_enr, args.win, args.ctx, args.min_active)
            clips.append(rec)
        print(f"{task}: {len(ids)} clips scored", flush=True)

    def region(cl, ws, we):
        t0s, t1s = int(cl["t0"] * cl["sr"]), int(cl["t1"] * cl["sr"])
        ov = max(0, min(we, t1s) - max(ws, t0s)) / (we - ws)
        return "overlap" if ov >= 0.5 else ("pre" if we <= t0s else "other")

    wrows = []
    for cl in clips:
        for ws, we, s, af in cl["wins"]:
            wrows.append(dict(task=cl["task"], id=cl["id"], ws=ws / cl["sr"], we=we / cl["sr"], sim=s, active=af,
                              region=region(cl, ws, we)))
    wdf = pd.DataFrame(wrows)
    wdf.to_csv(out / "windows.csv", index=False)
    scored = wdf.dropna(subset=["sim"])

    # ---------- threshold ----------
    if args.thr == "auto":
        grid = np.linspace(-0.2, 1.0, 601)
        even = scored[scored.id.astype(int) % 2 == 0]
        pos = even[(even.task == "user_interruption") & (even.region == "overlap")].sim.values
        neg = even[(even.task == "background_speech") & (even.region == "overlap")].sim.values
        if len(pos) == 0 or len(neg) == 0:
            raise SystemExit("auto threshold needs user_interruption and background_speech clips; pass --thr <float>")
        dist = [abs((pos < t).mean() - (neg >= t).mean()) for t in grid]
        thr = float(grid[int(np.argmin(dist))])
    else:
        thr = float(args.thr)
    print(f"threshold = {thr:.3f} ({'auto EER on even ids' if args.thr == 'auto' else 'fixed'})", flush=True)

    # ---------- pass 2: gate, write wavs, metrics ----------
    def gate(x, wins, t):
        keep = np.ones(len(x), dtype=bool)
        for ws, we, s, af in wins:
            if not np.isnan(s) and s < t:
                keep[ws:we] = False
        return keep

    def muted_frac(keep, act, fn, lo, hi):
        fkeep = keep[: len(act) * fn].reshape(len(act), fn).mean(axis=1) > 0.5
        fidx = np.arange(len(act)) * fn
        sel = act & (fidx >= lo) & (fidx < hi)
        return float((~fkeep[sel]).mean()) if sel.any() else np.nan

    rows = []
    for cl in clips:
        x, sr, fn, act = cl["x"], cl["sr"], cl["fn"], cl["act"]
        t0s, t1s = int(cl["t0"] * sr), int(cl["t1"] * sr)
        keep = gate(x, cl["wins"], thr)
        row = dict(task=cl["task"], id=cl["id"], thr=thr,
                   muted_overlap_frac=muted_frac(keep, act, fn, t0s, t1s),
                   muted_preoverlap_frac=muted_frac(keep, act, fn, 0, t0s),
                   muted_s=float((~keep).sum() / sr))
        d = out / "wavs" / ALIAS[cl["task"]]
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"{cl['id']}.wav", np.where(keep, x, 0.0).astype(np.float32), sr, subtype="PCM_16")
        if "xc" in cl:
            xc, cact = cl["xc"], cl["cact"]
            ckeep = gate(xc, cl["cwins"], thr)
            row["clean_muted_user_frac"] = muted_frac(ckeep, cact, fn, 0, len(xc))
            row["clean_muted_s"] = float((~ckeep).sum() / sr)
            dc = out / "clean_wavs" / ALIAS[cl["task"]]
            dc.mkdir(parents=True, exist_ok=True)
            sf.write(dc / f"{cl['id']}.wav", np.where(ckeep, xc, 0.0).astype(np.float32), sr, subtype="PCM_16")
        rows.append(row)
    cdf = pd.DataFrame(rows)
    cdf.to_csv(out / "clips.csv", index=False)

    def summarize(df):
        res = {}
        for task, g in df.groupby("task", sort=False):
            res[task] = {
                "n": int(len(g)),
                "muted_overlap_frac_mean": round(float(g.muted_overlap_frac.mean()), 3),
                "muted_overlap_frac_median": round(float(g.muted_overlap_frac.median()), 3),
                "clips_overlap_mostly_muted(>=50%)": round(float((g.muted_overlap_frac >= 0.5).mean()), 3),
                "muted_preoverlap_user_speech_frac_mean": round(float(g.muted_preoverlap_frac.mean()), 4),
            }
            if "clean_muted_user_frac" in g:
                res[task]["clean_muted_user_speech_frac_mean"] = round(float(g.clean_muted_user_frac.mean()), 4)
        return res

    res = {"data_root": str(data), "win": args.win, "ctx": args.ctx, "threshold": round(thr, 3),
           "threshold_rule": ("window-level EER (background_speech overlap vs user_interruption overlap), even ids"
                              if args.thr == "auto" else "fixed"),
           "all": summarize(cdf), "heldout_odd_ids": summarize(cdf[cdf.id.astype(int) % 2 == 1]),
           "window_sim_by_task_region": {
               f"{t}/{r}": {"n": int(len(g)), "median": round(float(g.sim.median()), 3),
                            "p10": round(float(g.sim.quantile(.1)), 3), "p90": round(float(g.sim.quantile(.9)), 3)}
               for (t, r), g in scored.groupby(["task", "region"]) if r != "other"}}
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["all"], indent=2))
    print("G0_GATE_DONE")


if __name__ == "__main__":
    main()
