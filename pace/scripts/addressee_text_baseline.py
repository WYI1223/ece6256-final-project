#!/usr/bin/env python3
"""Text-model annotators for "who is the last line addressed to" on the 40 same-words pairs x three contexts
(design/dialogue_test.md 37.2-37.3). Each model reads exactly what the human labeling page shows for one item
(labeling/addressee_human_v0/addressee_human_v0.html), one item per call, no key, no other item in context.

  python -I pace/scripts/addressee_text_baseline.py --judge deepseek mimo
  -> labeling/addressee_human_v0/model_<judge>.csv   (item, answer, confidence, error)
Keys come from .env through synth/configs/judges.json and are never printed. Resumable: finished items are kept.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DIR = REPO / "labeling" / "addressee_human_v0"

PROMPT = """Below is a written record of a short exchange. A user is talking to a voice assistant called {asst}. One other person, {other} ({rel}), is in the room with the user.
Lines in parentheses describe what happened; they are not speech.

{ctx}
User: {ev}

Who is the user's LAST line addressed to? Judge as a person in the room would, from the exchange alone.
Answer with JSON only: {{"addressee": "assistant" | "other" | "unsure", "confidence": 1 | 2 | 3}}  (3 = very sure)"""

NOTE = {"助手回答了": "{asst} answered", " 回答了": " answered", " 没有出声，过了几秒": " said nothing; a few seconds passed"}


def load_env():
    p = REPO / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def items():
    if (DIR / "items_blind.json").exists():
        return json.loads((DIR / "items_blind.json").read_text(encoding="utf-8"))
    html = (DIR / "addressee_human_v0.html").read_text(encoding="utf-8")
    return json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", html, re.S).group(1))


def render(it):
    out = []
    for who, text in it["lines"]:
        if who == "用户":
            out.append("User: " + text)
        elif who:
            out.append(who + ": " + text)
        else:
            t = text
            for a, b in NOTE.items():
                t = t.replace(a, b)
            out.append("(" + t.format(asst=it["asst"]) + ")")
    return PROMPT.format(asst=it["asst"], other=it["other"], rel=it["rel"], ctx="\n".join(out), ev=it["ev"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", nargs="+", required=True)
    ap.add_argument("--show", action="store_true", help="print the prompt of the first item and stop")
    ap.add_argument("--dir", default="labeling/addressee_human_v0", help="folder (under the repo) with items_blind.json; the model_<judge>.csv files go there")
    args = ap.parse_args()
    global DIR
    DIR = REPO / args.dir
    its = items()
    if args.show:
        print(render(its[0]))
        return
    load_env()
    cfg = {j["name"]: j for j in json.loads((REPO / "synth/configs/judges.json").read_text(encoding="utf-8"))["judges"]}
    for name in args.judge:
        j = cfg[name]
        key = os.environ.get(j["key_env"], "")
        if not key:
            print(name, ":", j["key_env"], "is empty, skipped")
            continue
        base = (os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"]).rstrip("/")
        outp = DIR / f"model_{name}.csv"
        done = {}
        if outp.exists():
            done = {int(r["item"]): r for r in csv.DictReader(open(outp, encoding="utf-8-sig")) if r.get("answer")}

        def call(it):
            if it["i"] in done:
                return done[it["i"]]
            body = {"model": j["model"], "messages": [{"role": "user", "content": render(it)}], "max_tokens": j.get("max_tokens", 200)}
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
                        d = json.loads(r.read().decode("utf-8"))
                    txt = d["choices"][0]["message"]["content"] or ""
                    m = re.search(r"\{.*?\}", txt, re.S)
                    o = json.loads(m.group(0))
                    a = str(o.get("addressee", "")).strip().lower()
                    if a not in ("assistant", "other", "unsure"):
                        raise ValueError("bad answer: " + txt[:80])
                    return {"item": it["i"], "answer": a, "confidence": o.get("confidence", ""), "error": ""}
                except urllib.error.HTTPError as e:
                    last = "HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:160])
                    if e.code in (401, 402, 403):
                        break
                except Exception as e:  # noqa: BLE001
                    last = "%s: %s" % (type(e).__name__, str(e)[:160])
                time.sleep(3 * (attempt + 1))
            return {"item": it["i"], "answer": "", "confidence": "", "error": last.replace(key, "<key>")}

        with ThreadPoolExecutor(max_workers=min(4, j.get("workers", 4))) as ex:
            rows = list(ex.map(call, its))
        with open(outp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["annotator", "item", "answer", "confidence", "error"])
            w.writeheader()
            for r in rows:
                w.writerow({"annotator": name, "item": r["item"], "answer": r["answer"], "confidence": r["confidence"], "error": r.get("error", "")})
        bad = [r for r in rows if not r["answer"]]
        print(f"{name}: {len(rows) - len(bad)} / {len(rows)} labeled" + (f"; first error: {bad[0]['error'][:120]}" if bad else ""))


if __name__ == "__main__":
    main()
