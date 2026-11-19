#!/usr/bin/env python3
"""G2 of the gating line (design/dialogue_test.md section 18.4): why did the adapters not learn the decision? The window
metrics of the frame-weighted training average over a hundred frames; the frames that decide whether Moshi answers are the
first ones after the event line ends. Teacher-forced forward over training samples, exactly as the trainer reads them (the
file from 0 s cut at --duration_sec, Mimi codes of both channels, the text stream laid out by moshi-finetune's Interleaver with
keep_main_only), for each model: the probability the model gives the real text token at event_end + k frames (k in
[--k0, --k1], 80 ms each), and the probability mass it puts on "a word" (anything but PAD / EPAD = starting or continuing to
speak), interruption samples against side-talk samples.

Models: --models name=base name=<consolidated dir with lora.safetensors + config.json> ... (the adapter is fused into the base
weights as in the evaluations). Samples: --n_per_class rows spread evenly over the interruption rows and over the side-talk
rows of the training lists (jsonl with "path", "kind", "pair_id"; the <id>.json beside each wav carries "event").

Output (--out prefix): <out>.csv, one row per model x sample x frame (p_real, p_pad, p_epad, p_word, real token kind), and
<out>.md with the tables, frame x (model x class): mean P(real token), mean P(word), and the onset table: under teacher
forcing the model sees its own previous tokens, so once a word has started the next frames are easy for every model; the
decision shows at the frames whose previous real token is PAD, split into those where the real stream starts (EPAD or a
word: P(start) = 1 - P(PAD) should be high) and those where it stays silent (P(start) should be low). --from_csv rebuilds
the .md from an existing .csv without the GPU.
Usage (GPU, moshi-ft venv, about 10 min for 200 samples x 3 models):
  python -I pace/scripts/g2_decision_frames.py --lists $W/configs/lora_dlg_fw01_s0_7169713.train.jsonl \
      $W/configs/lora_dlg_fw01_s0_7169713.train1.jsonl --n_per_class 100 --duration_sec 60 \
      --models base=base balanced=$W/runs/lora_dlg_balanced_s0_7166889/checkpoints/checkpoint_002000/consolidated \
               fw01=$W/runs/lora_dlg_fw01_s0_7169713/checkpoints/checkpoint_002000/consolidated \
      --finetune_dir $W/moshi-finetune --out pace/results/dialogue/train_v1/decision_frames
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def select_rows(lists: list[str], n_per_class: int) -> list[dict]:
    """n_per_class interruption rows and n_per_class side-talk rows, spread evenly over each list in file order."""
    rows_int, rows_st = [], []
    for p in lists:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    (rows_int if r.get("kind") == "int" else rows_st).append(r)

    def spread(rows, n):
        if len(rows) <= n:
            return rows
        idx = np.linspace(0, len(rows) - 1, n).round().astype(int)
        return [rows[i] for i in idx]

    return spread(rows_int, n_per_class) + spread(rows_st, n_per_class)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--n_per_class", type=int, default=100)
    ap.add_argument("--models", nargs="+", required=True, help="name=base | name=<consolidated dir>")
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--finetune_dir", required=True, help="moshi-finetune checkout (finetune.data.interleaver)")
    ap.add_argument("--duration_sec", type=float, default=60.0, help="the trainer's window (duration_sec of the run)")
    ap.add_argument("--k0", type=int, default=-4)
    ap.add_argument("--k1", type=int, default=12)
    ap.add_argument("--out", required=True, help="output prefix (.csv, .md)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--select_only", action="store_true", help="print the selected sample paths and exit (staging)")
    ap.add_argument("--from_csv", action="store_true", help="rebuild <out>.md from <out>.csv (no model, no GPU)")
    args = ap.parse_args()

    if args.from_csv:
        with open(str(Path(args.out)) + ".csv", encoding="utf-8", newline="") as fh:
            out_rows = [{k: (int(v) if k in ("frame", "event_start_frame", "event_end_frame", "real") else
                             float(v) if k.startswith("p_") else v) for k, v in r.items()} for r in csv.DictReader(fh)]
        write_tables(args, out_rows, [m for m in dict.fromkeys(r["model"] for r in out_rows)])
        return
    rows = select_rows(args.lists, args.n_per_class)
    if args.select_only:
        for r in rows:
            print(r["path"])
        return
    missing = [r["path"] for r in rows if not Path(r["path"]).exists() or not Path(r["path"]).with_suffix(".json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} samples missing (wav or json), e.g. {missing[:3]}")
    import torch
    import sphn
    from moshi.models import loaders
    sys.path.insert(0, args.finetune_dir)
    from finetune.data.interleaver import Interleaver, InterleavedTokenizer   # noqa: E402

    t0 = time.time()
    ckpt0 = loaders.CheckpointInfo.from_hf_repo(args.hf_repo)
    mimi = ckpt0.get_mimi(device=args.device)
    spm = ckpt0.get_text_tokenizer()
    sr = mimi.sample_rate
    fps = mimi.frame_rate
    n_max = int(args.duration_sec * sr)
    print(f"[data] {len(rows)} samples ({sum(r.get('kind') == 'int' for r in rows)} int), window {args.duration_sec} s, "
          f"frames event_end {args.k0:+d}..{args.k1:+d}", flush=True)
    out_rows = []
    for spec in args.models:
        name, src = spec.split("=", 1)
        t1 = time.time()
        if src == "base":
            lm = ckpt0.get_moshi(device=args.device, dtype=torch.bfloat16)
        else:
            d = Path(src)
            ck = loaders.CheckpointInfo.from_hf_repo(args.hf_repo, config_path=str(d / "config.json"), lora_weights=str(d / "lora.safetensors"))
            lm = ck.get_moshi(device=args.device, dtype=torch.bfloat16, fuse_lora=True)
        lm.eval()
        PAD, EPAD = lm.text_padding_token_id, lm.end_of_text_padding_id
        interleaver = Interleaver(spm, fps, PAD, EPAD, lm.zero_token_id, keep_main_only=True)
        itok = InterleavedTokenizer(mimi, interleaver, duration_sec=args.duration_sec)
        print(f"[model] {name} ({src}) loaded in {time.time() - t1:.1f}s; PAD {PAD}, EPAD {EPAD}", flush=True)
        n_done = 0
        for r in rows:
            wav, _ = sphn.read(r["path"], sample_rate=sr)
            sample = itok(wav[..., :n_max], 0.0, r["path"])
            codes = sample.codes.to(args.device)                              # [1, 17, T]
            with torch.no_grad():
                out = lm(codes)
            probs = torch.softmax(out.text_logits[0, 0].float(), dim=-1)   # [T, card], aligned with codes[0, 0]
            mask = out.text_mask[0, 0]
            ev = json.loads(Path(r["path"]).with_suffix(".json").read_text(encoding="utf-8"))["event"]
            k_end = int(round(float(ev["end"]) * fps))
            k_start = int(round(float(ev["start"]) * fps))
            real = codes[0, 0]
            for j in range(args.k0, args.k1 + 1):
                t = k_end + j
                if t < 0 or t >= probs.shape[0] or not bool(mask[t]):
                    continue
                rt = int(real[t])
                p_pad, p_epad = float(probs[t, PAD]), float(probs[t, EPAD])
                out_rows.append({"model": name, "kind": r.get("kind", ""), "cls": "int" if r.get("kind") == "int" else "st",
                                 "pair_id": r.get("pair_id", ""), "frame": j, "event_start_frame": k_start, "event_end_frame": k_end,
                                 "real": rt, "real_kind": "PAD" if rt == PAD else ("EPAD" if rt == EPAD else "word"),
                                 "p_real": round(float(probs[t, rt]), 5), "p_pad": round(p_pad, 5), "p_epad": round(p_epad, 5),
                                 "p_word": round(max(0.0, 1.0 - p_pad - p_epad), 5)})
            n_done += 1
            if n_done % 50 == 0:
                print(f"[model] {name}: {n_done} / {len(rows)} samples, {time.time() - t1:.0f}s", flush=True)
        del lm
        torch.cuda.empty_cache()
        print(f"[model] {name} done in {time.time() - t1:.0f}s", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(out_rows[0].keys())
    with open(str(out) + ".csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)
    write_tables(args, out_rows, [s.split("=", 1)[0] for s in args.models])
    print(f"wrote {out}.csv ({len(out_rows)} rows) and {out}.md in {time.time() - t0:.0f}s", flush=True)


def write_tables(args, out_rows: list, models: list) -> None:
    out = Path(args.out)
    agg = defaultdict(list)
    for r in out_rows:
        agg[(r["model"], r["cls"], r["frame"])].append(r)
    n_int = len({r["pair_id"] + r["kind"] for r in out_rows if r["cls"] == "int"})
    n_st = len({r["pair_id"] + r["kind"] for r in out_rows if r["cls"] == "st"})
    md = ["# Decision frames: the real text token right after the event line, teacher-forced (design section 18.4)", "",
          f"{n_int} interruption and {n_st} side-talk training samples ({', '.join(args.lists)}), the trainer's window from 0 s cut at "
          f"{args.duration_sec:g} s, Mimi codes of both channels, text stream laid out as in training. Frame k = event_end + k "
          f"(80 ms frames; event times from the sample's json). Per cell the mean over samples. `P(real)` = probability of the "
          "text token the sample actually has there (teacher forcing: the model has seen the true tokens before it); `P(word)` = "
          "probability mass on any token but PAD / EPAD, i.e. of speaking at that frame; `real word` = share of samples whose "
          "real token there is a word. Models: " + ", ".join(args.models) + ".", ""]

    def table(title, key, fmt="{:.3f}"):
        cols = [(m, c) for m in models for c in ("int", "st")]
        lines = [f"## {title}", "", "| frame | " + " | ".join(f"{m} {c}" for m, c in cols) + " |", "|---|" + "---|" * len(cols)]
        for j in range(args.k0, args.k1 + 1):
            cells = []
            for m, c in cols:
                v = agg.get((m, c, j), [])
                cells.append(fmt.format(float(np.mean([x[key] for x in v]))) if v else "–")
            lines.append(f"| {j:+d} | " + " | ".join(cells) + " |")
        return lines + [""]

    md += table("Mean P(real token)", "p_real")
    md += table("Mean P(word) = 1 - P(PAD) - P(EPAD)", "p_word")
    # onset table: frames whose previous real token is PAD, in the window from frame 0 on
    prev = {(r["model"], r["kind"], r["pair_id"], r["frame"]): r["real_kind"] for r in out_rows}
    onset = defaultdict(list)
    for r in out_rows:
        if r["frame"] < 0:
            continue
        pk = prev.get((r["model"], r["kind"], r["pair_id"], r["frame"] - 1))
        if pk != "PAD":
            continue
        kind = "starts" if r["real_kind"] != "PAD" else "stays silent"
        onset[(r["model"], r["cls"], kind)].append(r["p_word"] + r["p_epad"])
    md += ["## Decision frames: the previous real token is PAD (frames 0..+12); mean P(start) = 1 - P(PAD)", "",
           "`starts` = the real stream begins here (EPAD or a word): the model should give a high P(start); `stays silent` = the "
           "real token is PAD again: P(start) should be low. The gap between the two columns is what the model knows about when to "
           "speak; a difference between models here would be a learned decision, a difference only in P(real) above is wording.", "",
           "| model | class | starts: n | starts: P(start) | stays silent: n | stays silent: P(start) |", "|---|---|---|---|---|---|"]
    for m in models:
        for c in ("int", "st"):
            a, b = onset.get((m, c, "starts"), []), onset.get((m, c, "stays silent"), [])
            md.append(f"| {m} | {c} | {len(a)} | {np.mean(a):.3f} | {len(b)} | {np.mean(b):.3f} |" if a and b else f"| {m} | {c} | {len(a)} | – | {len(b)} | – |")
    md.append("")
    cols = [(m, c) for m in models[:1] for c in ("int", "st")]
    md += ["## Share of samples whose real token at the frame is a word (same for every model)", "",
           "| frame | " + " | ".join(c for _, c in cols) + " |", "|---|" + "---|" * len(cols)]
    for j in range(args.k0, args.k1 + 1):
        cells = []
        for m, c in cols:
            v = agg.get((m, c, j), [])
            cells.append(f"{np.mean([x['real_kind'] == 'word' for x in v]) * 100:.0f}% (n = {len(v)})" if v else "–")
        md.append(f"| {j:+d} | " + " | ".join(cells) + " |")
    md.append("")
    (Path(str(out) + ".md")).write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
