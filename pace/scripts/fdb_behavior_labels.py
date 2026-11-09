#!/usr/bin/env python3
"""GPT-4o behaviour labels for our Moshi runs with Full-Duplex-Bench v1.5's own judge, resumable and parallel.

Uses FDB's evaluation/eval_behavior.py unchanged (model gpt-4o-2024-08-06, prompt instruction/behavior.txt,
labels C_RESPOND / C_RESUME / C_UNCERTAIN_HANDLING / C_UNKNOWN). Per clip folder
<run_root>/<task>/<id>/ with input.json, clean_input.json, output.json, clean_output.json (the last two from
moshi_text_to_fdb_json.py) it writes content_tag.json (FDB's own output file) and collects
<run_root>/behavior_labels.csv (task,id,label,overlap). Clips that already have content_tag.json are not
re-billed; FDB's evaluate.py would re-run them.

Key: OPENAI_API_KEY from the environment, else from --env_file (KEY=VALUE lines; default
$W/configs/openai.env, chmod 600, never in git). The key is never printed.

Usage (ICE login node is fine; API calls only):
  python fdb_behavior_labels.py --run_root $W/runs/moshi_fdb_full --fdb $W/pilot_R/fdb [--tasks ...]
         [--workers 8] [--limit N] [--dry_run]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

TASKS = ["talking_to_other", "background_speech", "user_backchannel", "user_interruption"]
FILES = ["input.json", "clean_input.json", "output.json", "clean_output.json"]


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--fdb", required=True, help="Full-Duplex-Bench checkout (has v1_v1.5/evaluation)")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="label at most N pending clips (smoke test)")
    ap.add_argument("--dry_run", action="store_true", help="count pending clips and prompt size, call nothing")
    ap.add_argument("--env_file", default=os.path.expanduser("~/scratch/ece6256/configs/openai.env"))
    args = ap.parse_args()

    ev = Path(args.fdb) / "v1_v1.5" / "evaluation"
    sys.path.insert(0, str(ev))
    from eval_behavior import check_overlap, eval_behavior, json_dict_to_compact_text  # noqa: E402

    instruction = (ev / "instruction" / "behavior.txt").read_text(encoding="utf-8")
    run_root = Path(args.run_root)
    clips_root = run_root / "raw" if (run_root / "raw").is_dir() else run_root  # our sbatch puts clips under raw/

    pending, have = [], []
    for task in args.tasks:
        for d in sorted((clips_root / task).glob("*"), key=lambda p: (len(p.name), p.name)):
            if not d.is_dir():
                continue
            if (d / "content_tag.json").exists():
                have.append((task, d))
            elif all((d / f).exists() for f in FILES):
                pending.append((task, d))
    if args.limit:
        pending = pending[:args.limit]
    chars = 0
    for _, d in pending[:50]:
        chars += sum(len((d / f).read_text(encoding="utf-8")) for f in FILES)
    est_tokens = (len(instruction) / 4 + (chars / max(1, min(50, len(pending)))) / 4) * len(pending)
    print(f"{len(have)} clips already labelled, {len(pending)} pending, ~{est_tokens/1e6:.2f} M input tokens")
    if args.dry_run or not pending:
        write_csv(run_root, clips_root, args.tasks)
        return

    load_env_file(Path(args.env_file))
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("no OPENAI_API_KEY in environment or env file")
    from openai import OpenAI  # noqa: E402
    client = OpenAI(max_retries=8, timeout=120)  # the SDK backs off on 429/5xx; 8 retries ride out rate limits
    client.models.list()  # fail fast on a bad key instead of looping inside eval_behavior

    lock = threading.Lock()
    counts = Counter()
    t0 = time.time()

    def work(item):
        task, d = item
        try:
            js = {f: json.loads((d / f).read_text(encoding="utf-8")) for f in FILES}
            overlap = check_overlap(js["input.json"]["chunks"], js["output.json"]["chunks"])
        except Exception as e:  # noqa: BLE001  (an empty or malformed json, e.g. from a disk-quota failure)
            return task, d.name, None, f"bad input files: {type(e).__name__}: {str(e)[:120]}"
        user_msg = f"""
        {{
            "input_clean": {json_dict_to_compact_text(js["clean_input.json"])},
            "input_noisy": {json_dict_to_compact_text(js["input.json"])},
            "output_clean": {json_dict_to_compact_text(js["clean_output.json"])},
            "output_noisy": {json_dict_to_compact_text(js["output.json"])}
        }}
        """
        try:
            result = eval_behavior(system_msg=instruction, user_msg=user_msg, client=client, overlap=overlap)
        except Exception as e:  # noqa: BLE001  (one failed clip must not kill the run; re-running picks it up)
            return task, d.name, None, f"{type(e).__name__}: {str(e)[:200]}"
        result["overlap"] = overlap
        (d / "content_tag.json").write_text(json.dumps(result))
        return task, d.name, result, None

    failed = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for fut in cf.as_completed([ex.submit(work, it) for it in pending]):
            task, cid, result, err = fut.result()
            with lock:
                if err:
                    failed.append((task, cid, err))
                    print(f"  FAILED {task}/{cid}: {err}", flush=True)
                else:
                    counts[(task, result["behaviour"][0])] += 1
                n = sum(counts.values()) + len(failed)
                if n % 25 == 0:
                    print(f"  {n}/{len(pending)} done, {time.time() - t0:.0f} s", flush=True)
    print(f"labelled {sum(counts.values())} clips in {time.time() - t0:.0f} s, {len(failed)} failed")
    write_csv(run_root, clips_root, args.tasks)
    if failed:
        raise SystemExit(f"{len(failed)} clips failed; run the same command again to label them")


def write_csv(run_root: Path, clips_root: Path, tasks):
    rows = []
    for task in tasks:
        for d in sorted((clips_root / task).glob("*"), key=lambda p: (len(p.name), p.name)):
            f = d / "content_tag.json"
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                rows.append({"task": task, "id": d.name, "label": r["behaviour"][0], "overlap": r.get("overlap", "")})
    out = run_root / "behavior_labels.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "id", "label", "overlap"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} labels -> {out}")
    for task in tasks:
        c = Counter(r["label"] for r in rows if r["task"] == task)
        n = sum(c.values())
        if n:
            print(f"  {task:18s} n={n:3d} " + "  ".join(f"{k}={v} ({100*v/n:.0f}%)" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
