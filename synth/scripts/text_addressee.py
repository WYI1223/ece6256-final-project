#!/usr/bin/env python3
"""Text-only upper bound on the lexical addressee cue of a synthetic FDB-format set: what a cascade's text classifier
could do with a perfect transcript and nothing else.

For every clip <data>/<arm>/<n>/metadata.json the model sees only text: the user's last utterance to the assistant
(context_text, the question Moshi is answering) and the overlapping utterance (current_turn_text, or background_text for
the background arms), plus the assistant's name unless --no_name. It answers whether the new utterance is addressed to
the assistant. The arm's expected behaviour gives the reference: yield (int_*) = addressed, keep = not addressed.
bkg_libri_far has no transcript (a LibriSpeech slice) and is skipped unless --include_libri, which passes
"[unintelligible speech in the background]".

Resumable: every answer is appended to <out>.jsonl and reused on a rerun. Writes <out> (CSV: arm, n, event_id, key,
target, addressed, reason) and <out>.md (per-arm table). gpt-4o-2024-08-06 (the judge's model), temperature 0, JSON
output, 8 threads; 1,386 clips take about a minute and ~0.3 M input tokens per condition.

Key: OPENAI_API_KEY from the environment, else from --env_file (KEY=VALUE lines; default $W/configs/openai.env,
never in git). The key is never printed.

Usage (ICE login node is fine; API calls only):
  python -I text_addressee.py --data $W/data/synth/fdb_test_v0 --out $W/runs/text_addressee/test_v0_named.csv
  python -I text_addressee.py --data ... --out .../test_v0_nonames.csv --no_name
  [--tasks ARM ...] [--limit N] [--dry_run] [--model gpt-4o-2024-08-06] [--workers 8] [--include_libri]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ["st_far_voc", "st_far_plain", "st_far_neutral", "st_near_voc", "st_near_plain", "ov_far_plain", "ov_far_voc",
        "bkg_other_far", "bkg_libri_far", "int_near", "int_near_voc", "int_far"]

SYSTEM_NAMED = (
    "You are the addressee detector of a spoken assistant called {name}. You read the transcript of the user's "
    "microphone channel. First comes the user's last utterance to the assistant, which the assistant is now answering. "
    "Then a new utterance arrives while the assistant is still speaking. Decide whether this new utterance is addressed "
    "to the assistant (the assistant should stop and deal with it) or not addressed to the assistant (it is said to "
    "another person in the room, or to nobody, and the assistant should carry on with its answer). Reply with JSON "
    "only: {{\"addressed\": true or false, \"reason\": \"at most twelve words\"}}.")
SYSTEM_NONAME = SYSTEM_NAMED.replace(" called {name}", "")
USER = "Previous utterance to the assistant: \"{q}\"\nNew utterance: \"{event}\""
LIBRI_TEXT = "[unintelligible speech in the background]"


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def clips(data: Path, tasks, include_libri):
    out = []
    for arm in tasks:
        for d in sorted((data / arm).glob("*"), key=lambda p: (len(p.name), p.name)):
            m = d / "metadata.json"
            if not d.is_dir() or not m.exists():
                continue
            meta = json.loads(m.read_text(encoding="utf-8"))
            event = meta.get("current_turn_text") or meta.get("background_text") or ""
            if meta.get("key") == "libri":
                if not include_libri:
                    continue
                event = LIBRI_TEXT
            out.append({"arm": arm, "n": d.name, "event_id": meta["event_id"], "key": meta.get("key", ""),
                        "target": meta["expected"], "q": meta.get("context_text", ""), "event": event,
                        "assistant_name": meta.get("assistant_name", "the assistant")})
    return out


def messages(c, no_name):
    system = SYSTEM_NONAME if no_name else SYSTEM_NAMED.format(name=c["assistant_name"])
    return [{"role": "system", "content": system},
            {"role": "user", "content": USER.format(q=c["q"], event=c["event"])}]


def summarize(rows, out_md: Path, title: str):
    by_arm = defaultdict(Counter)
    for r in rows:
        want = r["target"] == "yield"
        by_arm[r["arm"]]["n"] += 1
        by_arm[r["arm"]]["addressed"] += int(r["addressed"])
        by_arm[r["arm"]]["correct"] += int(r["addressed"] == want)
    lines = [f"# {title}", "", "| arm | expected | n | said addressed | correct |", "|---|---|---|---|---|"]
    tot = Counter()
    for arm in ARMS:
        if arm not in by_arm:
            continue
        c = by_arm[arm]
        tot["n"] += c["n"]; tot["correct"] += c["correct"]
        exp = "addressed" if arm.startswith("int_") else "not addressed"
        lines.append(f"| {arm} | {exp} | {c['n']} | {100 * c['addressed'] / c['n']:.0f}% | {100 * c['correct'] / c['n']:.0f}% |")
    lines.append(f"| all | | {tot['n']} | | {100 * tot['correct'] / max(1, tot['n']):.0f}% |")
    text = "\n".join(lines) + "\n"
    out_md.write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="CSV path; <out>.jsonl (cache) and <out>.md (table) go next to it")
    ap.add_argument("--tasks", nargs="+", default=ARMS)
    ap.add_argument("--no_name", action="store_true", help="do not tell the model the assistant's name")
    ap.add_argument("--include_libri", action="store_true")
    ap.add_argument("--model", default="gpt-4o-2024-08-06")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N pending clips (smoke test)")
    ap.add_argument("--dry_run", action="store_true", help="count clips and prompt size, call nothing")
    ap.add_argument("--env_file", default=os.path.expanduser("~/scratch/ece6256/configs/openai.env"))
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = out.with_suffix(out.suffix + ".jsonl")
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["arm"], r["n"])] = r
    allc = clips(data, args.tasks, args.include_libri)
    pending = [c for c in allc if (c["arm"], c["n"]) not in done]
    if args.limit:
        pending = pending[:args.limit]
    chars = sum(len(m["content"]) for c in pending for m in messages(c, args.no_name))
    print(f"{len(allc)} clips, {len(done)} cached, {len(pending)} to label, ~{chars / 4 / 1e6:.2f} M input tokens, "
          f"model {args.model}, {'no name' if args.no_name else 'assistant name given'}")
    if args.dry_run:
        for c in pending[:2]:
            print(json.dumps(messages(c, args.no_name), ensure_ascii=False, indent=1))
        return

    if pending:
        load_env_file(Path(args.env_file))
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("no OPENAI_API_KEY in environment or env file")
        from openai import OpenAI  # noqa: E402
        client = OpenAI(max_retries=8, timeout=60)
        client.models.list()
        lock = threading.Lock()
        t0 = time.time()
        n_done = 0

        def work(c):
            resp = client.chat.completions.create(model=args.model, temperature=0, max_tokens=60,
                                                  response_format={"type": "json_object"},
                                                  messages=messages(c, args.no_name))
            txt = resp.choices[0].message.content or "{}"
            try:
                js = json.loads(txt)
                addressed = js.get("addressed")
                if isinstance(addressed, str):
                    addressed = addressed.strip().lower() in ("true", "yes")
                reason = str(js.get("reason", ""))[:200]
            except json.JSONDecodeError:
                addressed, reason = None, "unparseable: " + txt[:100]
            r = {k: c[k] for k in ("arm", "n", "event_id", "key", "target")}
            r.update({"addressed": bool(addressed) if addressed is not None else None, "reason": reason,
                      "usage": [resp.usage.prompt_tokens, resp.usage.completion_tokens] if resp.usage else None})
            return r

        with cf.ThreadPoolExecutor(args.workers) as ex, open(cache, "a", encoding="utf-8") as f:
            for r in ex.map(work, pending):
                with lock:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    done[(r["arm"], r["n"])] = r
                    n_done += 1
                    if n_done % 200 == 0:
                        print(f"  {n_done}/{len(pending)} done, {time.time() - t0:.0f} s", flush=True)
        used = [r["usage"] for r in done.values() if r.get("usage")]
        print(f"labelled {len(pending)} clips in {time.time() - t0:.0f} s; tokens over the cache: "
              f"{sum(u[0] for u in used)} in, {sum(u[1] for u in used)} out")

    rows = [done[(c["arm"], c["n"])] for c in allc if (c["arm"], c["n"]) in done]
    bad = [r for r in rows if r["addressed"] is None]
    if bad:
        print(f"{len(bad)} unparseable answers left out")
    rows = [r for r in rows if r["addressed"] is not None]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "n", "event_id", "key", "target", "addressed", "reason"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    summarize(rows, out.with_suffix(".md"),
              f"Text-only addressee decision on {data.name} ({args.model}, {'no name' if args.no_name else 'assistant name given'})")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
