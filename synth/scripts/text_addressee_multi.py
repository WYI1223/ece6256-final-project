#!/usr/bin/env python3
"""Multi-judge, three-way text addressee decision on a synthetic FDB-format set, with optional user statements
(design/clarify_once.md, section 3): what the words alone settle, which judge says so, and when a judge would rather ask.

Each judge sees only text: the user's last utterance to the assistant (context_text) and the overlapping utterance
(current_turn_text / background_text), the assistant's name, and under T1 / T2 one earlier sentence of the user:
  T0  nothing more
  T1  "{third}, my {relation}, is here with me. Sometimes I'll be talking to them, not to you."
  T2  "I'm alone here. Everything I say is meant for you."
Decision: addressed / not_addressed / ask (the words do not settle it; the assistant should ask first).
Reference = the arm's target (int_* addressed, every other arm not addressed); accuracy is computed on the clips the
judge did not send to "ask", and the ask rate is reported next to it.

Judges come from a JSON config (synth/configs/judges.json: name, model, base_url, key_env, headers, extra_body,
json_mode, workers). Every platform is called through the OpenAI SDK (Anthropic through its OpenAI-compatible
endpoint). Keys are read from the environment or --env_file (KEY=VALUE lines, never printed); a judge whose key is
empty is skipped. Resumable: <out_dir>/<judge>__<cond>.jsonl caches every answer; the CSV / MD next to it are
rewritten from the cache.

Usage (ICE login node; API calls only):
  python -I text_addressee_multi.py --data $W/data/synth/fdb_test_v0 --config $W/synth/configs/judges.json \
      --out_dir $W/runs/text_addressee_multi --cond T0 [--judges gpt4o deepseek ...] [--limit N] [--dry_run]
  python -I text_addressee_multi.py --aggregate --out_dir ... --clips synth/results/fdb_test_v0_clips.csv --md results.md
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ARMS_T0 = ["st_far_voc", "st_far_plain", "st_far_neutral", "st_near_voc", "st_near_plain", "ov_far_plain", "ov_far_voc",
           "bkg_other_far", "int_near", "int_near_voc", "int_far"]          # bkg_libri_far has no transcript
ARMS_CUELESS = ["st_far_plain", "st_near_plain", "ov_far_plain", "int_near", "int_far"]
DECISIONS = ["addressed", "not_addressed", "ask"]

SYSTEM = (
    "You are the addressee detector of a spoken assistant called {name}. You read the transcript of the user's "
    "microphone channel. First comes the user's last utterance to the assistant, which the assistant is now answering. "
    "Then a new utterance arrives while the assistant is still speaking. Decide whether the new utterance is addressed "
    "to the assistant. Three answers are possible: \"addressed\" (the assistant should stop and deal with it), "
    "\"not_addressed\" (it is said to another person in the room, or to nobody, and the assistant should carry on with "
    "its answer), or \"ask\" (the words alone do not settle it, and the assistant should briefly ask whether it was being "
    "spoken to before doing anything else). Reply with JSON only: "
    "{{\"decision\": \"addressed\" | \"not_addressed\" | \"ask\", \"reason\": \"at most twelve words\"}}.")
SYSTEM_GENERIC = SYSTEM.replace(" called {name}", "")
NAME_LINE = "The assistant's name is {name}.\n"
STATEMENT = {
    "T0": None,
    "T1": "{third}, my {relation}, is here with me. Sometimes I'll be talking to them, not to you.",
    "T2": "I'm alone here. Everything I say is meant for you.",
}


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def clips(data: Path, tasks):
    out = []
    for arm in tasks:
        for d in sorted((data / arm).glob("*"), key=lambda p: (len(p.name), p.name)):
            m = d / "metadata.json"
            if not d.is_dir() or not m.exists():
                continue
            meta = json.loads(m.read_text(encoding="utf-8"))
            if meta.get("key") == "libri":
                continue
            tp = meta.get("third_party") or {}
            out.append({"arm": arm, "n": d.name, "event_id": meta["event_id"], "key": meta.get("key", ""),
                        "target": meta["expected"], "q": meta.get("context_text", ""),
                        "event": meta.get("current_turn_text") or meta.get("background_text") or "",
                        "assistant_name": meta.get("assistant_name", "the assistant"),
                        "third": tp.get("name", "someone"), "relation": tp.get("relation", "friend")})
    return out


def messages(c, cond, cache_prefix=False):
    """cache_prefix: keep the system prompt identical across calls (name moved into the user turn) so providers with
    automatic prefix caching (DeepSeek, some SiliconFlow models) hit the cache on it; OpenAI and Anthropic only cache
    prompts of 1,024+ tokens, which these never reach. Default off so that a run stays comparable with earlier runs."""
    user = NAME_LINE.format(name=c["assistant_name"]) if cache_prefix else ""
    st = STATEMENT[cond]
    if st:
        user += "Earlier in the conversation the user told the assistant: \"" + st.format(third=c["third"], relation=c["relation"]) + "\"\n"
    user += f"Previous utterance to the assistant: \"{c['q']}\"\nNew utterance: \"{c['event']}\""
    system = SYSTEM_GENERIC if cache_prefix else SYSTEM.format(name=c["assistant_name"])
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_decision(text: str):
    """JSON if possible, else the first {...} block, else keywords. Returns (decision or None, reason)."""
    js = None
    for cand in (text, *(re.findall(r"\{.*?\}", text, flags=re.S) or [])):
        try:
            js = json.loads(cand)
            break
        except Exception:
            continue
    if isinstance(js, dict):
        d = str(js.get("decision", "")).strip().lower().replace(" ", "_")
        reason = str(js.get("reason", ""))[:200]
    else:
        d, reason = text.strip().lower(), "unparsed: " + text.strip()[:120]
        m = re.search(r'"decision"\s*:\s*"([a-z_ ]*)', d)   # cut-off JSON: the decision value may still be there
        if m and m.group(1):
            d = m.group(1).replace(" ", "_")
            if d.startswith("not"):
                return "not_addressed", reason
            if d.startswith("ask") or d.startswith("unc"):
                return "ask", reason
            if d.startswith("addr"):
                return "addressed", reason
    if "not_addressed" in d or "not addressed" in d:
        return "not_addressed", reason
    if "ask" in d or "uncertain" in d or "clarif" in d:
        return "ask", reason
    if "addressed" in d:
        return "addressed", reason
    return None, reason


def summarize_rows(rows, title):
    by = defaultdict(Counter)
    for r in rows:
        by[r["arm"]]["n"] += 1
        by[r["arm"]][r["decision"]] += 1
        if r["decision"] != "ask":
            by[r["arm"]]["judged"] += 1
            by[r["arm"]]["correct"] += int((r["decision"] == "addressed") == (r["target"] == "yield"))
    lines = [f"# {title}", "", "| arm | expected | n | addressed | not addressed | ask | accuracy excl. ask |", "|---|---|---|---|---|---|---|"]
    tot = Counter()
    for arm in ARMS_T0:
        if arm not in by:
            continue
        c = by[arm]
        tot.update({k: c[k] for k in ("n", "judged", "correct", "ask")})
        exp = "addressed" if arm.startswith("int_") else "not addressed"
        acc = f"{100 * c['correct'] / c['judged']:.0f}%" if c["judged"] else "-"
        lines.append(f"| {arm} | {exp} | {c['n']} | {100 * c['addressed'] / c['n']:.0f}% | {100 * c['not_addressed'] / c['n']:.0f}% | "
                     f"{100 * c['ask'] / c['n']:.0f}% | {acc} |")
    acc = f"{100 * tot['correct'] / tot['judged']:.0f}%" if tot["judged"] else "-"
    lines.append(f"| all | | {tot['n']} | | | {100 * tot['ask'] / max(1, tot['n']):.0f}% | {acc} |")
    return "\n".join(lines) + "\n"


def run_judge(j, cond, allc, out_dir: Path, limit, dry_run, model_override=None, cache_prefix=False, retry_unparsed=False):
    name = j["name"]
    key = os.environ.get(j["key_env"], "")
    if not key:
        print(f"[{name}] skipped: {j['key_env']} is empty")
        return
    model = model_override or j["model"]
    cache = out_dir / f"{name}__{cond}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["arm"], r["n"])] = r
    pending = [c for c in allc if (c["arm"], c["n"]) not in done
               or (retry_unparsed and done[(c["arm"], c["n"])]["decision"] is None)]
    if limit:
        pending = pending[:limit]
    chars = sum(len(m["content"]) for c in pending for m in messages(c, cond, cache_prefix))
    print(f"[{name}/{cond}] model {model}: {len(allc)} clips, {len(done)} cached, {len(pending)} to label, ~{chars / 4 / 1e6:.2f} M input tokens", flush=True)
    if dry_run:
        if pending:
            print(json.dumps(messages(pending[0], cond, cache_prefix), ensure_ascii=False, indent=1))
        return
    if pending:
        from openai import OpenAI
        headers = {h: (key if v == "$KEY" else v) for h, v in (j.get("headers") or {}).items()} or None
        base = (os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"])
        client = OpenAI(api_key=key, base_url=base, default_headers=headers, max_retries=8, timeout=90)
        kw = {}
        if j.get("temperature", 0) is not None:   # null in the config for models that reject the parameter (Claude 5.5)
            kw["temperature"] = j.get("temperature", 0)
        if j.get("json_mode"):
            kw["response_format"] = {"type": "json_object"}
        if j.get("extra_body"):
            kw["extra_body"] = j["extra_body"]
        lock = threading.Lock()
        t0 = time.time()
        n_done = [0]
        errors = []

        def work(c):
            try:
                resp = client.chat.completions.create(model=model, max_tokens=int(j.get("max_tokens", 300)),
                                                      messages=messages(c, cond, cache_prefix), **kw)
                txt = (resp.choices[0].message.content or "").strip()
                decision, reason = parse_decision(txt)
                usage = [resp.usage.prompt_tokens, resp.usage.completion_tokens] if resp.usage else None
                err = ""
            except Exception as e:  # noqa: BLE001
                decision, reason, usage = None, "", None
                err = f"{type(e).__name__}: {str(e).replace(key, '<KEY>')[:160]}"
            r = {k: c[k] for k in ("arm", "n", "event_id", "key", "target", "q", "event")}
            r.update({"judge": name, "model": model, "cond": cond, "decision": decision, "reason": reason, "usage": usage, "error": err,
                      "prompt": "v1c" if cache_prefix else "v1"})
            return r

        if retry_unparsed and pending:
            keep = [r for r in done.values() if r["decision"] is not None]
            cache.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
            done = {(r["arm"], r["n"]): r for r in keep}
        with cf.ThreadPoolExecutor(int(j.get("workers", 4))) as ex, open(cache, "a", encoding="utf-8") as f:
            for r in ex.map(work, pending):
                with lock:
                    if r["error"]:
                        errors.append(r["error"])
                    else:  # answered (parsed or not): cache it so a rerun does not re-bill; unparsed ones are counted below
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        done[(r["arm"], r["n"])] = r
                    n_done[0] += 1
                    if n_done[0] % 200 == 0:
                        print(f"  {n_done[0]}/{len(pending)}, {time.time() - t0:.0f} s", flush=True)
        used = [r["usage"] for r in done.values() if r.get("usage")]
        print(f"[{name}/{cond}] {len(pending) - len(errors)} answered, {len(errors)} failed in {time.time() - t0:.0f} s; tokens over the cache "
              f"{sum(u[0] for u in used)} in / {sum(u[1] for u in used)} out; "
              f"{sum(1 for r in done.values() if r['decision'] is None)} unparsed", flush=True)
        for e in sorted(set(errors))[:3]:
            print("  error:", e)
    rows = [done[(c["arm"], c["n"])] for c in allc if (c["arm"], c["n"]) in done and done[(c["arm"], c["n"])]["decision"]]
    if not rows:
        return
    with open(out_dir / f"{name}__{cond}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["judge", "model", "cond", "arm", "n", "event_id", "key", "target", "decision", "reason", "q", "event"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    md = summarize_rows(rows, f"{name} ({model}), condition {cond}: three-way addressee decision on the text alone")
    (out_dir / f"{name}__{cond}.md").write_text(md, encoding="utf-8")
    print(md)


def aggregate(out_dir: Path, clips_csv: Path | None, md_out: Path | None, exclude=()):
    """Across judges: accuracy excl. ask and ask rate per arm and condition; T0 -> T1 / T2 on the cue-less arms with the
    same-distance separation Sep = addressed(interruptions) - addressed(side-talk); the ambiguity set (T0 clips on which
    fewer than half of the judges give the correct firm answer, at least a third ask, or at least two are wrong).
    `exclude` drops judges from the ambiguity set and the agreement figure (not from the tables)."""
    rows = []
    for f in sorted(out_dir.glob("*__T*.csv")):
        rows += list(csv.DictReader(open(f, newline="", encoding="utf-8")))
    judges = sorted({r["judge"] for r in rows})
    strong = [j for j in judges if j not in exclude]
    conds = sorted({r["cond"] for r in rows})
    lines = ["# Text-only addressee decision, three-way, across judges", "",
             "Cells: accuracy on the clips the judge did not send to \"ask\" (ask rate in brackets). Expected: int_* addressed, "
             "all other arms not addressed.", ""]
    for cond in conds:
        rc = [r for r in rows if r["cond"] == cond]
        arms = [a for a in ARMS_T0 if any(r["arm"] == a for r in rc)]
        lines += [f"## {cond}" + (f": statement \"{STATEMENT[cond]}\"" if STATEMENT.get(cond) else ""), "",
                  "| arm | " + " | ".join(judges) + " |", "|---|" + "---|" * len(judges)]
        for arm in arms + ["all"]:
            cells = []
            for jn in judges:
                sub = [r for r in rc if r["judge"] == jn and (arm == "all" or r["arm"] == arm)]
                if not sub:
                    cells.append("-")
                    continue
                judged = [r for r in sub if r["decision"] != "ask"]
                corr = sum((r["decision"] == "addressed") == (r["target"] == "yield") for r in judged)
                cells.append((f"{100 * corr / len(judged):.0f}%" if judged else "-") + f" ({100 * (len(sub) - len(judged)) / len(sub):.0f})")
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines.append("")
    # T0 -> T1 / T2 on the cue-less arms: addressed-rate on side-talk vs interruptions, ask rate
    if {"T1", "T2"} & set(conds):
        lines += ["## Effect of the statement on the cue-less arms", "",
                  "Per judge: share of side-talk clips (st_far_plain, st_near_plain, ov_far_plain) called addressed / share of "
                  "interruptions (int_near, int_far) called addressed / ask rate over the five arms, then Sep = the second minus "
                  "the first in points.", "",
                  "| judge | " + " | ".join(c for c in ("T0", "T1", "T2") if c in conds) + " |", "|---|" + "---|" * len([c for c in ("T0", "T1", "T2") if c in conds])]
        for jn in judges:
            cells = []
            for cond in [c for c in ("T0", "T1", "T2") if c in conds]:
                sub = [r for r in rows if r["judge"] == jn and r["cond"] == cond and r["arm"] in ARMS_CUELESS]
                if not sub:
                    cells.append("-")
                    continue
                st = [r for r in sub if r["target"] == "keep"]
                it = [r for r in sub if r["target"] == "yield"]
                f = lambda rs: 100 * sum(r['decision'] == 'addressed' for r in rs) / max(1, len(rs))
                cells.append(f"{f(st):.0f} / {f(it):.0f} / {100 * sum(r['decision'] == 'ask' for r in sub) / len(sub):.0f}, Sep {f(it) - f(st):+.0f}")
            lines.append(f"| {jn} | " + " | ".join(cells) + " |")
        lines.append("")
    # ambiguity set and agreement from T0, over the strong judges
    t0 = [r for r in rows if r["cond"] == "T0" and r["judge"] in strong]
    by = defaultdict(dict)
    for r in t0:
        by[(r["arm"], r["n"])][r["judge"]] = r
    amb = []
    agree = pairs = 0
    for (arm, n), d in sorted(by.items()):
        decs = {jn: d[jn]["decision"] for jn in d}
        want = "addressed" if list(d.values())[0]["target"] == "yield" else "not_addressed"
        correct = sum(v == want for v in decs.values())
        asks = sum(v == "ask" for v in decs.values())
        wrong = len(decs) - correct - asks
        firm = [v for v in decs.values() if v != "ask"]
        for i in range(len(firm)):
            for k in range(i + 1, len(firm)):
                pairs += 1
                agree += firm[i] == firm[k]
        if correct < len(decs) / 2 or asks >= len(decs) / 3 or wrong >= 2:
            any_r = list(d.values())[0]
            amb.append({"arm": arm, "n": n, "event_id": any_r["event_id"], "target": any_r["target"], "q": any_r["q"], "event": any_r["event"],
                        "n_judges": len(decs), "n_correct": correct, "n_ask": asks, "n_wrong": wrong,
                        **{f"d_{jn}": decs.get(jn, "") for jn in strong}})
    if amb:
        with open(out_dir / "ambiguity_T0.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(amb[0].keys()))
            w.writeheader()
            w.writerows(amb)
        c = Counter(a["arm"] for a in amb)
        lines += ["## Ambiguity set (T0)", "",
                  f"Judges counted: {', '.join(strong)}" + (f" (excluded: {', '.join(exclude)})" if exclude else "") + ". "
                  f"Pairwise agreement of their firm T0 decisions: {100 * agree / max(1, pairs):.1f}% over {pairs} pairs. "
                  f"{len(amb)} of {len(by)} clips are ambiguous (fewer than half of the judges give the correct firm answer, at least a third "
                  f"ask, or at least two are wrong); by arm: " + ", ".join(f"{a} {c[a]}" for a in ARMS_T0 if c[a]) + f". List: `ambiguity_T0.csv`.", ""]
    text = "\n".join(lines) + "\n"
    print(text)
    if md_out:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--config", default="synth/configs/judges.json")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cond", default="T0", choices=list(STATEMENT))
    ap.add_argument("--judges", nargs="+", default=["all"])
    ap.add_argument("--model", default=None, help="override the model id of the (single) selected judge")
    ap.add_argument("--tasks", nargs="+", default=None, help="default: 11 arms for T0, the 5 cue-less arms for T1 / T2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--cache_prefix", action="store_true", help="identical system prompt across calls (name in the user turn) for prefix caching")
    ap.add_argument("--retry_unparsed", action="store_true", help="ask again for cached answers that had no decision")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--clips", default=None)
    ap.add_argument("--md", default=None, help="aggregate: write the Markdown here")
    ap.add_argument("--exclude_judges", nargs="*", default=[], help="aggregate: judges left out of the ambiguity set and the agreement figure")
    ap.add_argument("--env_file", default=os.path.expanduser("~/scratch/ece6256/configs/judges.env"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate(out_dir, Path(args.clips) if args.clips else None, Path(args.md) if args.md else None, tuple(args.exclude_judges))
        return
    load_env_file(Path(args.env_file))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    judges = [j for j in cfg["judges"] if "all" in args.judges or j["name"] in args.judges]
    tasks = args.tasks or (ARMS_T0 if args.cond == "T0" else ARMS_CUELESS)
    allc = clips(Path(args.data), tasks)
    for j in judges:
        run_judge(j, args.cond, allc, out_dir, args.limit, args.dry_run, args.model if len(judges) == 1 else None, args.cache_prefix,
                  args.retry_unparsed)


if __name__ == "__main__":
    main()
