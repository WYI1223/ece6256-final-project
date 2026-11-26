#!/usr/bin/env python3
"""Text annotators read every leaf of the branching scripts (design/dialogue_test.md section 41) and say who the user's last
line is addressed to. A leaf is kept only if every annotator gives the answer the script was built for, and training uses
whole pairs only ("kept_pairs": both leaves of a pair kept), so that every kept last line is heard in both of its contexts.
Same prompt and the same way of showing the exchange as for the 85 test pairs (pace/scripts/addressee_text_baseline.py):
what the assistant said is shown as "(<assistant> answered)", the other person's lines are shown in full.

  python -I synth/scripts/verify_context_trees.py --trees synth/events/context_trees_v1.jsonl --judge deepseek mimo [--wait_offpeak]
  -> labeling/context_trees_v1/model_<judge>.csv  (tree, leaf, expected, answer, confidence, error); resumable
  -> synth/events/context_trees_v1_kept.jsonl     (the trees with "kept_leaves"), labeling/context_trees_v1/summary.md

Keys come from .env through synth/configs/judges.json and are never printed. DeepSeek is not called in its peak hours.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pace" / "scripts"))
from addressee_text_baseline import PROMPT, load_env  # noqa: E402

WANT = {"me": "assistant", "other": "other"}


def peak():
    t = time.gmtime()
    return t.tm_wday < 5 and (1 <= t.tm_hour < 4 or 6 <= t.tm_hour < 10)


def render(t, leaf):
    asst, other, rel = t["names"]["assistant"], t["third_party"]["name"], t["third_party"]["relation"]
    seq = t["prefix"] + t["leaves"][leaf]
    k = next(i for i, x in enumerate(seq) if x.get("last"))
    out = []
    for x in seq[:k]:
        if x["who"] == "user":
            out.append("User: " + x["text"])
        elif x["who"] == "other":
            out.append(other + ": " + x["text"])
        else:
            out.append("(" + asst + " answered)")
    return PROMPT.format(asst=asst, other=other, rel=rel, ctx="\n".join(out), ev=seq[k]["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", required=True)
    ap.add_argument("--judge", nargs="+", required=True)
    ap.add_argument("--dir", default=None, help="folder for the annotators' answers (default labeling/<trees file stem>)")
    ap.add_argument("--show", action="store_true", help="print the prompts of the first tree and stop")
    ap.add_argument("--wait_offpeak", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(l) for l in Path(args.trees).read_text(encoding="utf-8").splitlines() if l.strip()]
    trees = [t for t in rows if "leaves" in t]
    stem = Path(args.trees).stem
    d = REPO / (args.dir or "labeling/" + stem)
    items = [(t, leaf) for t in trees for leaf in sorted(t["leaves"])]
    if args.show:
        for leaf in sorted(trees[0]["leaves"]):
            print("-----", leaf, "expected", trees[0]["expect"][leaf])
            print(render(trees[0], leaf))
        return
    d.mkdir(parents=True, exist_ok=True)
    load_env()
    cfg = {j["name"]: j for j in json.loads((REPO / "synth/configs/judges.json").read_text(encoding="utf-8"))["judges"]}
    answers = {}
    for name in args.judge:
        j = cfg[name]
        key = os.environ.get(j["key_env"], "")
        if not key:
            raise SystemExit(j["key_env"] + " is empty")
        while name == "deepseek" and peak():
            if not args.wait_offpeak:
                raise SystemExit("deepseek peak hours (UTC %s): not called" % time.strftime("%H:%M", time.gmtime()))
            time.sleep(120)
        base = (os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"]).rstrip("/")
        outp = d / f"model_{name}.csv"
        done = {}
        if outp.exists():
            done = {(r["tree"], r["leaf"]): r for r in csv.DictReader(open(outp, encoding="utf-8-sig")) if r.get("answer")}
        usage = {"in": 0, "out": 0}
        stop = {"why": ""}

        def call(it):
            t, leaf = it
            if (t["id"], leaf) in done:
                return done[(t["id"], leaf)]
            row = {"tree": t["id"], "leaf": leaf, "expected": WANT[t["expect"][leaf]], "answer": "", "confidence": "", "error": ""}
            if stop["why"] or (name == "deepseek" and peak()):
                row["error"] = stop["why"] or "peak hours began"
                return row
            body = {"model": j["model"], "messages": [{"role": "user", "content": render(t, leaf)}], "max_tokens": j.get("max_tokens", 200)}
            if j.get("temperature", 0) is not None:
                body["temperature"] = 0
            if j.get("json_mode"):
                body["response_format"] = {"type": "json_object"}
            body.update(j.get("extra_body") or {})
            hdr = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
            hdr.update(j.get("headers") or {})
            req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode("utf-8"), headers=hdr)
            last = ""
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        dd = json.loads(r.read().decode("utf-8"))
                    usage["in"] += dd.get("usage", {}).get("prompt_tokens", 0)
                    usage["out"] += dd.get("usage", {}).get("completion_tokens", 0)
                    txt = dd["choices"][0]["message"]["content"] or ""
                    o = json.loads(re.search(r"\{.*?\}", txt, re.S).group(0))
                    a = str(o.get("addressee", "")).strip().lower()
                    if a not in ("assistant", "other", "unsure"):
                        raise ValueError("bad answer: " + txt[:80])
                    row.update(answer=a, confidence=o.get("confidence", ""))
                    return row
                except urllib.error.HTTPError as e:
                    last = "HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:160])
                    if e.code in (401, 402, 403):
                        stop["why"] = "the account refused the call (%s)" % e.code
                        break
                except Exception as e:  # noqa: BLE001
                    last = "%s: %s" % (type(e).__name__, str(e)[:160])
                time.sleep(3 * (attempt + 1))
            row["error"] = last.replace(key, "<key>")
            return row

        with ThreadPoolExecutor(max_workers=j.get("workers", 4)) as ex:
            res = list(ex.map(call, items))
        with open(outp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["annotator", "tree", "leaf", "expected", "answer", "confidence", "error"])
            w.writeheader()
            for r in res:
                w.writerow({"annotator": name, **{k: r.get(k, "") for k in ["tree", "leaf", "expected", "answer", "confidence", "error"]}})
        bad = [r for r in res if not r["answer"]]
        print(f"{name}: {len(res) - len(bad)} / {len(res)} labeled; tokens in {usage['in']} out {usage['out']}" + (f"; first error: {bad[0]['error'][:120]}" if bad else ""), flush=True)
        if stop["why"]:
            raise SystemExit(name + ": " + stop["why"] + " - stopped, tell the user")
        answers[name] = {(r["tree"], r["leaf"]): r["answer"] for r in res}

    # what is kept: a leaf on which every annotator gives the answer it was built for
    L = [f"# Text annotators on the leaves of {stem}", "", f"Annotators: {', '.join(args.judge)}. A leaf is kept when all of them give the built-for answer. {len(trees)} trees.", "",
         "| leaf | built for | " + " | ".join(f"{n} agrees" for n in args.judge) + " | kept |", "|---|---|" + "---|" * (len(args.judge) + 1)]
    kept = {t["id"]: [] for t in trees}
    miss = 0
    for leaf in sorted(trees[0]["leaves"]):
        cnt, k = Counter(), 0
        for t in trees:
            want = WANT[t["expect"][leaf]]
            got = [answers[n].get((t["id"], leaf), "") for n in args.judge]
            miss += sum(g == "" for g in got)
            for n, g in zip(args.judge, got):
                cnt[n] += g == want
            if all(g == want for g in got):
                kept[t["id"]].append(leaf)
                k += 1
        L.append(f"| {leaf} | {WANT[trees[0]['expect'][leaf]]} | " + " | ".join(f"{cnt[n]} / {len(trees)}" for n in args.judge) + f" | {k} / {len(trees)} |")
    pairs = Counter()
    for t in trees:
        for nm, (a, b) in t["pairs"].items():
            pairs[nm] += a in kept[t["id"]] and b in kept[t["id"]]
    L += ["", "Pairs with both leaves kept: " + ", ".join(f"{nm} {c} / {len(trees)}" for nm, c in pairs.items()) + ".",
          f"Leaves kept in all: {sum(len(v) for v in kept.values())} / {6 * len(trees)}; trees with all six kept: {sum(len(v) == 6 for v in kept.values())}; answers missing: {miss}."]
    (d / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    outk = Path(args.trees).with_name(stem + "_kept.jsonl")
    with open(outk, "w", encoding="utf-8", newline="\n") as f:
        head = dict(rows[0]) if "_meta" in rows[0] else {"_meta": {}}
        head["_meta"] = dict(head["_meta"], kept_by=list(args.judge), leaves_kept=sum(len(v) for v in kept.values()), answers_missing=miss)
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for t in trees:
            kp = [nm for nm, (x, y) in t["pairs"].items() if x in kept[t["id"]] and y in kept[t["id"]]]
            f.write(json.dumps(dict(t, kept_leaves=kept[t["id"]], kept_pairs=kp), ensure_ascii=False) + "\n")
    print("\n".join(L[4:]))
    print("->", outk)


if __name__ == "__main__":
    main()
