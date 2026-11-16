#!/usr/bin/env python3
"""Behaviour labels for our runs with Full-Duplex-Bench v1.5's own judge prompt, resumable and parallel, with any judge of
synth/configs/judges.json and repeated passes (design/task_pool.md: a panel of judges with repeated runs, kappa between
them, the disputed clips to humans).

Default (--judge gpt4o --runs 1) is FDB's pipeline unchanged: evaluation/eval_behavior.py with gpt-4o-2024-08-06,
seed 1, prompt instruction/behavior.txt, labels C_RESPOND / C_RESUME / C_UNCERTAIN_HANDLING / C_UNKNOWN. Per clip folder
<run_root>/<task>/<id>/ with input.json, clean_input.json, output.json, clean_output.json it writes content_tag.json (FDB's
own file name) and collects <run_root>/behavior_labels.csv. Any other judge, or a further pass, calls the same prompt
through the OpenAI SDK with the judge's base_url / model / options from judges.json and writes
content_tag.<judge>.<run>.json and behavior_labels.<judge>.<run>.csv, so every pass is kept (gpt4o's original labels are
judge gpt4o, run 1). GPT-4o passes >= 2 use seed = run. Existing tag files are never re-billed.

Keys: the variable named in the judge's key_env, from the environment or from --env_file (KEY=VALUE lines; defaults: ICE
configs/openai.env and configs/judges.env, and the repo .env; never printed, stripped from error texts).
Then pace/scripts/judge_panel.py: agreement within and between judges, the panel label, the sheets for the manual read.

Usage (login node or laptop; API calls only, needs the openai package):
  python -I fdb_behavior_labels.py --run_root $W/runs/moshi_synth_test_v0 --fdb $W/pilot_R/fdb --tasks st_near_plain int_near
  python -I fdb_behavior_labels.py ... --judge deepseek --runs 2            # two passes of DeepSeek
  python -I fdb_behavior_labels.py ... --judge sf_qwen3_32b --runs 2 --dry_run
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

TASKS = ["talking_to_other", "background_speech", "user_backchannel", "user_interruption"]
FILES = ["input.json", "clean_input.json", "output.json", "clean_output.json"]
REPO = Path(__file__).resolve().parents[2]
DEFAULT_ENV = [os.path.expanduser("~/scratch/ece6256/configs/openai.env"), os.path.expanduser("~/scratch/ece6256/configs/judges.env"),
               str(REPO / ".env")]
_SECRETS: list[str] = []


def redact(s: str) -> str:
    for k in _SECRETS:
        if k:
            s = s.replace(k, "<key>")
    return re.sub(r"(key=)[^&\s'\"]+", r"\1<redacted>", s)


def load_env_files(paths) -> None:
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def tag_name(judge: str, run: int) -> str:
    return "content_tag.json" if (judge == "gpt4o" and run == 1) else f"content_tag.{judge}.{run}.json"


def csv_name(judge: str, run: int) -> str:
    return "behavior_labels.csv" if (judge == "gpt4o" and run == 1) else f"behavior_labels.{judge}.{run}.csv"


def make_client(j: dict):
    from openai import OpenAI
    key = os.environ.get(j["key_env"], "")
    if not key:
        raise SystemExit(f"{j['key_env']} is empty: put it in an env file (--env_file) or the environment")
    _SECRETS.append(key)
    base = os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"]
    return OpenAI(api_key=key, base_url=base, default_headers=j.get("headers") or None, max_retries=0, timeout=120)


def call_judge(client, j: dict, system_msg: str, user_msg: str, run: int):
    """One label with the judge's options; returns (parsed result, usage dict). Retries with backoff."""
    from eval_behavior import parse_eval  # noqa: E402  (FDB's parser: the json with the behaviour list)
    kw = {"model": j["model"], "messages": [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]}
    if j.get("json_mode"):
        kw["response_format"] = {"type": "json_object"}
    if j.get("max_tokens"):
        kw["max_tokens"] = j["max_tokens"]
    if "temperature" in j and j["temperature"] is not None:
        kw["temperature"] = j["temperature"]
    if j.get("extra_body"):
        kw["extra_body"] = j["extra_body"]
    if j["name"] == "gpt4o":
        kw["seed"] = run
    last = ""
    for attempt in range(6):
        try:
            r = client.chat.completions.create(**kw)
            text = r.choices[0].message.content or ""
            result = parse_eval(text)
            u = getattr(r, "usage", None)
            return result, {"prompt_tokens": getattr(u, "prompt_tokens", 0), "completion_tokens": getattr(u, "completion_tokens", 0)} if u else {}
        except Exception as e:  # noqa: BLE001  (rate limit, transient, unparsable answer)
            last = redact(f"{type(e).__name__}: {str(e)[:200]}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True)
    ap.add_argument("--fdb", required=True, help="Full-Duplex-Bench checkout (has v1_v1.5/evaluation)")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--judge", default="gpt4o", help="name in --judges_json (gpt4o = FDB's own judge and pipeline)")
    ap.add_argument("--runs", type=int, default=1, help="passes per clip; each pass has its own tag file and CSV")
    ap.add_argument("--judges_json", default=str(REPO / "synth" / "configs" / "judges.json"))
    ap.add_argument("--workers", type=int, default=None, help="default: the judge's workers entry, else 8")
    ap.add_argument("--limit", type=int, default=0, help="label at most N pending (clip, run) pairs (smoke test)")
    ap.add_argument("--dry_run", action="store_true", help="count pending clips and prompt size, call nothing")
    ap.add_argument("--env_file", nargs="+", default=DEFAULT_ENV)
    args = ap.parse_args()

    ev = Path(args.fdb) / "v1_v1.5" / "evaluation"
    sys.path.insert(0, str(ev))
    from eval_behavior import check_overlap, eval_behavior, json_dict_to_compact_text  # noqa: E402

    judges = {j["name"]: j for j in json.loads(Path(args.judges_json).read_text(encoding="utf-8"))["judges"]}
    if args.judge not in judges:
        raise SystemExit(f"--judge {args.judge} is not in {args.judges_json} (have: {', '.join(judges)})")
    j = judges[args.judge]
    workers = args.workers or j.get("workers") or 8
    instruction = (ev / "instruction" / "behavior.txt").read_text(encoding="utf-8")
    run_root = Path(args.run_root)
    clips_root = run_root / "raw" if (run_root / "raw").is_dir() else run_root  # our sbatch puts clips under raw/

    pending, have = [], Counter()
    for task in args.tasks:
        for d in sorted((clips_root / task).glob("*"), key=lambda p: (len(p.name), p.name)):
            if not d.is_dir() or not all((d / f).exists() for f in FILES):
                continue
            for run in range(1, args.runs + 1):
                if (d / tag_name(args.judge, run)).exists():
                    have[run] += 1
                else:
                    pending.append((task, d, run))
    if args.limit:
        pending = pending[: args.limit]
    chars = 0
    for _, d, _ in pending[:50]:
        chars += sum(len((d / f).read_text(encoding="utf-8")) for f in FILES)
    est_tokens = (len(instruction) / 4 + (chars / max(1, min(50, len(pending)))) / 4) * len(pending)
    print(f"judge {args.judge} ({j['model']}), runs {args.runs}: {dict(have)} already labelled per run, {len(pending)} pending, "
          f"~{est_tokens / 1e6:.2f} M input tokens")
    if args.dry_run or not pending:
        for run in range(1, args.runs + 1):
            write_csv(run_root, clips_root, args.tasks, args.judge, run)
        return

    load_env_files(args.env_file)
    legacy = args.judge == "gpt4o"            # FDB's own call path for gpt4o run 1 (seed 1, its retry loop)
    client = make_client(j)
    try:
        client.models.list()                   # fail fast on a bad key
    except Exception as e:  # noqa: BLE001  (some endpoints have no /models; the first label will tell)
        print(f"  (models.list not available: {redact(str(e)[:80])})")

    lock = threading.Lock()
    counts, usage_tot = Counter(), Counter()
    t0 = time.time()

    def work(item):
        task, d, run = item
        try:
            js = {f: json.loads((d / f).read_text(encoding="utf-8")) for f in FILES}
            overlap = check_overlap(js["input.json"]["chunks"], js["output.json"]["chunks"])
        except Exception as e:  # noqa: BLE001  (an empty or malformed json)
            return task, d.name, run, None, f"bad input files: {type(e).__name__}: {str(e)[:120]}"
        user_msg = f"""
        {{
            "input_clean": {json_dict_to_compact_text(js["clean_input.json"])},
            "input_noisy": {json_dict_to_compact_text(js["input.json"])},
            "output_clean": {json_dict_to_compact_text(js["clean_output.json"])},
            "output_noisy": {json_dict_to_compact_text(js["output.json"])}
        }}
        """
        try:
            if legacy and run == 1:
                from openai import OpenAI
                result = eval_behavior(system_msg=instruction, user_msg=user_msg, client=OpenAI(max_retries=8, timeout=120), overlap=overlap)
                usage = {}
            else:
                result, usage = call_judge(client, j, instruction, user_msg, run)
        except Exception as e:  # noqa: BLE001  (one failed clip must not kill the run; re-running picks it up)
            return task, d.name, run, None, redact(f"{type(e).__name__}: {str(e)[:200]}")
        result["overlap"] = overlap
        result.update({"judge": args.judge, "model": j["model"], "run": run, "usage": usage})
        (d / tag_name(args.judge, run)).write_text(json.dumps(result))
        return task, d.name, run, result, None

    failed = []
    with cf.ThreadPoolExecutor(workers) as ex:
        for fut in cf.as_completed([ex.submit(work, it) for it in pending]):
            task, cid, run, result, err = fut.result()
            with lock:
                if err:
                    failed.append((task, cid, run, err))
                    print(f"  FAILED {task}/{cid} run {run}: {err}", flush=True)
                else:
                    counts[(task, result["behaviour"][0])] += 1
                    for k, v in (result.get("usage") or {}).items():
                        usage_tot[k] += v
                n = sum(counts.values()) + len(failed)
                if n % 25 == 0:
                    print(f"  {n}/{len(pending)} done, {time.time() - t0:.0f} s", flush=True)
    print(f"labelled {sum(counts.values())} (clip, run) pairs in {time.time() - t0:.0f} s, {len(failed)} failed"
          + (f"; tokens in {usage_tot['prompt_tokens']} out {usage_tot['completion_tokens']}" if usage_tot else ""))
    for run in range(1, args.runs + 1):
        write_csv(run_root, clips_root, args.tasks, args.judge, run)
    if failed:
        raise SystemExit(f"{len(failed)} labels failed; run the same command again to fill them in")


def write_csv(run_root: Path, clips_root: Path, tasks, judge: str, run: int):
    rows = []
    for task in tasks:
        for d in sorted((clips_root / task).glob("*"), key=lambda p: (len(p.name), p.name)):
            f = d / tag_name(judge, run)
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                rows.append({"task": task, "id": d.name, "label": r["behaviour"][0], "overlap": r.get("overlap", ""), "judge": judge, "run": run})
    if not rows:
        return
    out = run_root / csv_name(judge, run)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "id", "label", "overlap", "judge", "run"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} labels -> {out}")
    for task in tasks:
        c = Counter(r["label"] for r in rows if r["task"] == task)
        n = sum(c.values())
        if n:
            print(f"  {task:18s} n={n:3d} " + "  ".join(f"{k}={v} ({100 * v / n:.0f}%)" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
