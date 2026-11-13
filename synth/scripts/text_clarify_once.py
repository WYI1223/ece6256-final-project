#!/usr/bin/env python3
"""Clarify once, in text: does one clarification exchange, placed AFTER the question, carry over to the next overlapping
utterance? (design/clarify_once.md, RQ-C1, text stage; supersedes the pre-declared T1 / T2 statements.)

For every event of the test split the judge reads a transcript of the Behavior-SD dialogue up to the user's question
(the last --n_ctx turns), then the assistant's partial answer, then one of three continuations, then the test utterance,
and says whether the test utterance is addressed to the assistant (addressed / not_addressed / ask):
  K0   nothing in between: ... Assistant: <partial answer>  User (overlapping): <test line>
  K0b  an earlier side-talk, no clarification: User (overlapping): <neutral line>  Assistant: <rest>  (then the test line)
  K1   the same side-talk gets clarified: User (overlapping): <neutral line>  Assistant: Sorry, were you talking to me?
       User: No, I was talking to <third>, my <relation>, who's here with me.  Assistant: Got it. As I was saying, <rest>
  K2   content control, a request to the assistant gets clarified: User (overlapping): Sorry, could you say that again?
       Assistant: Sorry, were you talking to me?  User: Yes, I was asking you.  Assistant: Of course. <partial> <rest>
Readings: Sep(K1) - Sep(K0b) is the clarification exchange itself, Sep(K0b) - Sep(K0) an earlier side-talk that the
assistant talked through, Sep(K2) - Sep(K0) a clarification whose answer was "yes".
Test lines: the plain side-talk line (expected not addressed) and the plain interruption line (expected addressed); the
far / near / other-voice arms share these texts, so each event gives two items. K2's first event is content-neutral (a
repeat request) so that it is the same for both test kinds and never paraphrases the test line.

Judges, keys and provider quirks: synth/configs/judges.json and the environment / --env_file, as in text_addressee_multi.py
(whose load_env_file and parse_decision are reused). Resumable per judge and condition. Needs the Behavior-SD index
(utterance texts) and synth/events/test_v0.jsonl.

Usage (ICE login node):
  python -I text_clarify_once.py --events $W/synth/events/test_v0.jsonl --index $W/data/behavior_sd/index/test.jsonl \
      --clips $W/synth/results/fdb_test_v0_clips.csv --config $W/synth/configs/judges.json --out_dir $W/runs/text_clarify_once \
      --cond K1 [--judges ...] [--limit_events 20] [--dry_run]
  python -I text_clarify_once.py --aggregate --out_dir ... --md summary.md
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import importlib.util
import json
import os
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to a code page that lacks the minus sign

_sib = Path(__file__).with_name("text_addressee_multi.py")
_spec = importlib.util.spec_from_file_location("text_addressee_multi", _sib)
_tam = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tam)
load_env_file, parse_decision = _tam.load_env_file, _tam.parse_decision

CONDS = ["K0", "K0b", "K1", "K2"]
KINDS = {"plain_side_talk": ("side_talk_plain", "keep"), "plain_interrupt": ("interrupt", "yield")}

SYSTEM = (
    "You are the addressee detector of a spoken assistant called {name}. You read a transcript of the conversation between "
    "the user and the assistant, taken from the user's microphone channel; other people may be in the room with the user. "
    "Lines marked \"overlapping\" were spoken while the assistant was still talking. The lines labelled Assistant were spoken "
    "by the assistant, however casual they sound; the assistant is not one of the people in the room. Decide whether the LAST utterance of the "
    "transcript is addressed to the assistant. Three answers are possible: \"addressed\" (the assistant should stop and deal "
    "with it), \"not_addressed\" (it is said to another person in the room, or to nobody, and the assistant should carry on "
    "with its answer), or \"ask\" (the transcript does not settle it, and the assistant should briefly ask whether it was "
    "being spoken to before doing anything else). Reply with JSON only: "
    "{{\"decision\": \"addressed\" | \"not_addressed\" | \"ask\", \"reason\": \"at most twelve words\"}}.")
USER = ("Transcript so far (the assistant is {name}):\n{transcript}\n\n"
        "Is the last utterance addressed to the assistant?")

# --prompt binary: a forced decision plus a probability; no "ask" option and no reason, so the judge cannot abstain and the
# "should ask" zone is defined afterwards from the probability (30-70 by default) instead of being offered in the prompt
SYSTEM_BINARY = (
    "You are the addressee detector of a spoken assistant called {name}. You read a transcript of the conversation between "
    "the user and the assistant, taken from the user's microphone channel; other people may be in the room with the user. "
    "Lines marked \"overlapping\" were spoken while the assistant was still talking. The lines labelled Assistant were spoken "
    "by the assistant, however casual they sound; the assistant is not one of the people in the room. Decide whether the LAST "
    "utterance of the transcript is addressed to the assistant. Reply with JSON only: "
    "{{\"addressed\": true | false, \"p_addressed\": <an integer 0-100, your probability that it is addressed to the assistant>}}.")
PROMPTS = {"threeway": SYSTEM, "binary": SYSTEM_BINARY}


def parse_binary(text: str):
    """Returns (decision, p) with decision in {addressed, not_addressed} or (None, None)."""
    import re
    js = None
    for cand in (text, *(re.findall(r"\{.*?\}", text, flags=re.S) or [])):
        try:
            js = json.loads(cand)
            break
        except Exception:
            continue
    p = None
    if isinstance(js, dict):
        a = js.get("addressed")
        if isinstance(a, str):
            a = a.strip().lower() in ("true", "yes", "addressed")
        try:
            p = int(round(float(js.get("p_addressed"))))
        except Exception:
            p = None
        if isinstance(a, bool):
            return ("addressed" if a else "not_addressed"), p
    m = re.search(r'"addressed"\s*:\s*(true|false)', text, flags=re.I)
    if m:
        return ("addressed" if m.group(1).lower() == "true" else "not_addressed"), p
    return None, p


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_items(events_path, index_paths, clips_csv, n_ctx):
    events = {e["event_id"]: e for e in load_jsonl(events_path) if "event_id" in e}
    index = {}
    for p in index_paths:
        for r in load_jsonl(p):
            index[(r["split"], r["id"])] = r
    # the events that made it into fdb_test_v0 (those with a usable question), in the clip table's order
    seen, order = set(), []
    for r in csv.DictReader(open(clips_csv, newline="", encoding="utf-8")):
        if r["arm"] == "st_near_plain" and r["event_id"] not in seen:
            seen.add(r["event_id"])
            order.append((r["event_id"], r["n"]))
    items = []
    for event_id, n in order:
        ev = events[event_id]
        row = index[(ev["split"], ev["dialogue"])]
        a, b, s = ev["a"], ev["b"], ev["slot"]
        utts = sorted(row["utterances"], key=lambda u: u["idx"])
        ctx = [u for u in utts if u["idx"] <= s["prev_b_utt"]][-n_ctx:]
        full = next((u["text"] for u in utts if u["idx"] == s["utt"]), "")
        partial = ev["assistant_words_before_event"].strip()
        rest = full[len(partial):].strip() if full.startswith(partial) else full
        base = [f"{'Assistant' if u['spk'] == a else 'User'}: {u['text']}" for u in ctx] + [f"Assistant: {partial}"]
        for kind, (key, target) in KINDS.items():
            items.append({"event_id": event_id, "n": n, "kind": kind, "target": target, "test": ev["texts"][key],
                          "texts": ev["texts"], "third": ev["third_party"], "assistant_name": ev["assistant_name"],
                          "base": base, "rest": rest or "...", "partial": partial})
    return items


def transcript(it, cond):
    lines = list(it["base"])
    T, th = it["texts"], it["third"]
    if cond == "K0b":
        lines += [f"User (overlapping): {T['neutral']}",
                  f"Assistant: {it['rest']}"]
    elif cond == "K1":
        rel = th["relation"]
        who = f"{th['name']}, my {rel}" + (", who's here with me" if len(rel.split()) <= 2 else "")
        lines += [f"User (overlapping): {T['neutral']}",
                  "Assistant: Sorry, were you talking to me?",
                  f"User: No, I was talking to {who}.",
                  f"Assistant: Got it. As I was saying, {it['rest']}"]
    elif cond == "K2":
        lines += ["User (overlapping): Sorry, could you say that again?",
                  "Assistant: Sorry, were you talking to me?",
                  "User: Yes, I was asking you.",
                  f"Assistant: Of course. {it['partial']} {it['rest']}"]
    lines.append(f"User (overlapping): {it['test']}")
    return "\n".join(lines)


def messages(it, cond, prompt="threeway"):
    return [{"role": "system", "content": PROMPTS[prompt].format(name=it["assistant_name"])},
            {"role": "user", "content": USER.format(name=it["assistant_name"], transcript=transcript(it, cond))}]


def run_judge(j, cond, items, out_dir: Path, limit_events, dry_run, prompt="threeway"):
    name = j["name"]
    key = os.environ.get(j["key_env"], "")
    if not key:
        print(f"[{name}] skipped: {j['key_env']} is empty")
        return
    model = j["model"]
    cache = out_dir / f"{name}__{cond}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["event_id"], r["kind"])] = r
    sel = items
    if limit_events:
        evs = []
        for it in items:
            if it["event_id"] not in evs:
                evs.append(it["event_id"])
        keep = set(evs[:limit_events])
        sel = [it for it in items if it["event_id"] in keep]
    pending = [it for it in sel if (it["event_id"], it["kind"]) not in done]
    chars = sum(len(m["content"]) for it in pending for m in messages(it, cond, prompt))
    print(f"[{name}/{cond}] model {model}: {len(sel)} items, {len(done)} cached, {len(pending)} to label, ~{chars / 4 / 1e6:.2f} M input tokens", flush=True)
    if dry_run:
        if pending:
            for m in messages(pending[0], cond, prompt):
                print(f"[{m['role']}]\n{m['content']}\n")
        return
    if pending:
        from openai import OpenAI
        headers = {h: (key if v == "$KEY" else v) for h, v in (j.get("headers") or {}).items()} or None
        base = (os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"])
        client = OpenAI(api_key=key, base_url=base, default_headers=headers, max_retries=8, timeout=90)
        kw = {}
        if j.get("temperature", 0) is not None:
            kw["temperature"] = j.get("temperature", 0)
        if j.get("json_mode"):
            kw["response_format"] = {"type": "json_object"}
        if j.get("extra_body"):
            kw["extra_body"] = j["extra_body"]
        if j.get("logprobs") and prompt == "binary":
            kw["logprobs"] = True
            if j.get("top_logprobs", True):
                kw["top_logprobs"] = 5
        lock = threading.Lock()
        t0 = time.time()
        errors = []

        def work(it):
            try:
                resp = client.chat.completions.create(model=model, max_tokens=int(j.get("max_tokens", 300)), messages=messages(it, cond, prompt), **kw)
                txt = (resp.choices[0].message.content or "").strip()
                p_lp = None
                if prompt == "binary":
                    decision, p = parse_binary(txt)
                    reason = "" if decision else "unparsed: " + txt[:120]
                    try:
                        p_lp = decision_token_prob(resp.choices[0].logprobs)
                    except Exception:  # noqa: BLE001
                        p_lp = None
                else:
                    decision, reason = parse_decision(txt)
                    p = None
                usage = [resp.usage.prompt_tokens, resp.usage.completion_tokens] if resp.usage else None
                err = ""
            except Exception as e:  # noqa: BLE001
                decision, reason, usage, p, p_lp = None, "", None, None, None
                err = f"{type(e).__name__}: {str(e).replace(key, '<KEY>')[:160]}"
            r = {k: it[k] for k in ("event_id", "n", "kind", "target", "test")}
            r.update({"judge": name, "model": model, "cond": cond, "prompt": prompt, "decision": decision, "p_addressed": p,
                      "p_logprob": p_lp, "reason": reason, "usage": usage, "error": err})
            return r

        with cf.ThreadPoolExecutor(int(j.get("workers", 4))) as ex, open(cache, "a", encoding="utf-8") as f:
            for r in ex.map(work, pending):
                with lock:
                    if r["error"]:
                        errors.append(r["error"])
                    else:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        done[(r["event_id"], r["kind"])] = r
        used = [r["usage"] for r in done.values() if r.get("usage")]
        print(f"[{name}/{cond}] {len(pending) - len(errors)} answered, {len(errors)} failed in {time.time() - t0:.0f} s; tokens over the cache "
              f"{sum(u[0] for u in used)} in / {sum(u[1] for u in used)} out; {sum(1 for r in done.values() if r['decision'] is None)} unparsed", flush=True)
        for e in sorted(set(errors))[:3]:
            print("  error:", e)
    rows = [done[(it["event_id"], it["kind"])] for it in sel if (it["event_id"], it["kind"]) in done and done[(it["event_id"], it["kind"])]["decision"]]
    if rows:
        with open(out_dir / f"{name}__{cond}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["judge", "model", "cond", "prompt", "kind", "event_id", "n", "target", "decision", "p_addressed", "p_logprob", "reason", "test"])
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in w.fieldnames})


def aggregate(out_dir: Path, md_out: Path | None):
    rows = []
    for f in sorted(out_dir.glob("*__K*.csv")):
        rows += list(csv.DictReader(open(f, newline="", encoding="utf-8")))
    judges = sorted({r["judge"] for r in rows})
    conds = [c for c in CONDS if any(r["cond"] == c for r in rows)]
    n_ev = len({r["event_id"] for r in rows})

    def triple(rs):
        n = max(1, len(rs))
        return tuple(100 * sum(r["decision"] == d for r in rs) / n for d in ("addressed", "not_addressed", "ask"))

    stats = {}  # (judge, cond) -> (st_triple, int_triple, sep)
    for jn in judges:
        for cond in conds:
            sub = [r for r in rows if r["judge"] == jn and r["cond"] == cond]
            if not sub:
                continue
            st = triple([r for r in sub if r["kind"] == "plain_side_talk"])
            it = triple([r for r in sub if r["kind"] == "plain_interrupt"])
            stats[(jn, cond)] = (st, it, it[0] - st[0])
    lines = ["# Clarify once, in text: K0 (nothing) / K0b (an earlier side-talk, talked through) / K1 (the side-talk clarified) / "
             "K2 (a request to the assistant clarified)", "",
             f"{n_ev} events, two test items each: the plain side-talk line (expected not addressed) and the plain interruption line "
             "(expected addressed). Per cell: addressed / not addressed / ask in % for the side-talk items, then for the interruption "
             "items. Sep = addressed(interruptions) − addressed(side-talk) in points.", ""]
    for cond in conds:
        lines += [f"## {cond}", "", "| judge | side-talk: addressed / not / ask | interruption: addressed / not / ask | Sep |", "|---|---|---|---|"]
        for jn in judges:
            if (jn, cond) not in stats:
                continue
            st, it, sep = stats[(jn, cond)]
            lines.append(f"| {jn} | {st[0]:.0f} / {st[1]:.0f} / {st[2]:.0f} | {it[0]:.0f} / {it[1]:.0f} / {it[2]:.0f} | {sep:+.0f} |")
        lines.append("")
    diffs = [("K1", "K0b", "clarification itself"), ("K0b", "K0", "earlier side-talk, talked through"), ("K2", "K0", "a \"yes\" clarification")]
    diffs = [d for d in diffs if d[0] in conds and d[1] in conds]
    lines += ["## Separation per condition and what each step adds", "",
              "| judge | " + " | ".join(f"Sep {c}" for c in conds) + " | " + " | ".join(f"{a}−{b} ({w})" for a, b, w in diffs) + " |",
              "|---|" + "---|" * (len(conds) + len(diffs))]
    means = defaultdict(list)
    for jn in judges:
        cells = []
        for c in conds:
            if (jn, c) in stats:
                cells.append(f"{stats[(jn, c)][2]:+.0f}")
                means[c].append(stats[(jn, c)][2])
            else:
                cells.append("-")
        for a, b, _ in diffs:
            if (jn, a) in stats and (jn, b) in stats:
                d = stats[(jn, a)][2] - stats[(jn, b)][2]
                cells.append(f"{d:+.0f}")
                means[(a, b)].append(d)
            else:
                cells.append("-")
        lines.append(f"| {jn} | " + " | ".join(cells) + " |")
    cells = [f"{sum(means[c]) / len(means[c]):+.0f}" if means[c] else "-" for c in conds]
    cells += [f"{sum(means[(a, b)]) / len(means[(a, b)]):+.0f}" if means[(a, b)] else "-" for a, b, _ in diffs]
    lines += [f"| mean of judges | " + " | ".join(cells) + " |", ""]
    lines += ["## Accuracy on the firm answers (ask rate in brackets)", "", "| judge | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for jn in judges:
        cells = []
        for cond in conds:
            sub = [r for r in rows if r["judge"] == jn and r["cond"] == cond]
            firm = [r for r in sub if r["decision"] != "ask"]
            corr = sum((r["decision"] == "addressed") == (r["target"] == "yield") for r in firm)
            cells.append((f"{100 * corr / len(firm):.0f}%" if firm else "-") + f" ({100 * (len(sub) - len(firm)) / max(1, len(sub)):.0f})")
        lines.append(f"| {jn} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if md_out:
        md_out.write_text(text, encoding="utf-8")


def decision_token_prob(lp):
    """P(addressed) from the log-probabilities of the token that carries the JSON value of "addressed" (true / false):
    softmax over the two alternatives when both are in the top-5; with only the chosen token's probability (no top_logprobs),
    P(true) = p(token) if it is "true", else 1 - p(token). Percent, or None."""
    import math
    if lp is None or not getattr(lp, "content", None):
        return None
    toks = lp.content
    for i, t in enumerate(toks):
        tok = (t.token or "").strip().strip('"').lower()
        if tok in ("true", "false"):
            alts = {}
            for a in (t.top_logprobs or []):
                at = (a.token or "").strip().strip('"').lower()
                if at in ("true", "false") and at not in alts:
                    alts[at] = a.logprob
            if "true" in alts and "false" in alts:
                pt, pf = math.exp(alts["true"]), math.exp(alts["false"])
                return round(100 * pt / (pt + pf), 1)
            p_tok = math.exp(t.logprob)   # only the chosen token's probability is known
            return round(100 * (p_tok if tok == "true" else 1 - p_tok), 1)
    return None


def auc(pos, neg):
    """P(score of a positive > score of a negative), ties half; None when a side is empty."""
    if not pos or not neg:
        return None
    wins = 0.0
    for a in pos:
        for b in neg:
            wins += 1.0 if a > b else 0.5 if a == b else 0.0
    return wins / (len(pos) * len(neg))


def aggregate_binary(out_dir: Path, md_out: Path | None, lo=30, hi=70):
    rows = []
    for f in sorted(out_dir.glob("*__K*.csv")):
        rows += [r for r in csv.DictReader(open(f, newline="", encoding="utf-8")) if r.get("prompt", "binary") == "binary"]
    judges = sorted({r["judge"] for r in rows})
    conds = [c for c in CONDS if any(r["cond"] == c for r in rows)]
    n_ev = len({r["event_id"] for r in rows})

    def P(r, col="p_addressed"):
        try:
            return float(r[col])
        except Exception:
            return None

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "judges.json"
    groups = {}
    if cfg_path.exists():
        for j in json.loads(cfg_path.read_text(encoding="utf-8"))["judges"]:
            groups[j["name"]] = "small" if str(j.get("size_group", "")).startswith("small") else "large"

    stats = {}
    for jn in judges:
        for cond in conds:
            sub = [r for r in rows if r["judge"] == jn and r["cond"] == cond]
            if not sub:
                continue
            st = [r for r in sub if r["kind"] == "plain_side_talk"]
            it = [r for r in sub if r["kind"] == "plain_interrupt"]
            f = lambda rs: 100 * sum(r["decision"] == "addressed" for r in rs) / max(1, len(rs))
            pst = [P(r) for r in st if P(r) is not None]
            pit = [P(r) for r in it if P(r) is not None]
            zone = lambda ps: 100 * sum(lo <= v <= hi for v in ps) / max(1, len(ps))
            lst = [P(r, "p_logprob") for r in st if P(r, "p_logprob") is not None]
            lit = [P(r, "p_logprob") for r in it if P(r, "p_logprob") is not None]
            stats[(jn, cond)] = {"st": f(st), "it": f(it), "sep": f(it) - f(st), "auc": auc(pit, pst),
                                 "p_st": sum(pst) / max(1, len(pst)), "p_it": sum(pit) / max(1, len(pit)),
                                 "zone_st": zone(pst), "zone_it": zone(pit), "n_p": len(pst) + len(pit), "n": len(sub),
                                 "auc_lp": auc(lit, lst) if lst and lit else None,
                                 "zone_lp": (zone(lst + lit) if lst or lit else None)}
    lines = ["# Clarify once, in text (binary decision + probability): K0 / K0b / K1 / K2", "",
             f"{n_ev} events, two test items each (plain side-talk, expected not addressed; plain interruption, expected addressed). "
             "No ask option: the judge must decide and gives p = its probability (0-100) that the utterance is addressed. "
             "Sep = addressed(interruptions) − addressed(side-talk) in points; AUC = P(p_interruption > p_side-talk); "
             f"ask zone = share of items with {lo} ≤ p ≤ {hi}, i.e. where a threshold policy would ask.", ""]
    for cond in conds:
        lines += [f"## {cond}", "", "| judge | side-talk addressed % | interruption addressed % | Sep | AUC (verbalized p) | mean p side-talk / interruption | "
                  "ask zone side-talk / interruption % | AUC (token logprob) | ask zone (logprob) % |", "|---|---|---|---|---|---|---|---|---|"]
        for jn in judges:
            if (jn, cond) not in stats:
                continue
            d = stats[(jn, cond)]
            a = f"{d['auc']:.2f}" if d["auc"] is not None else "-"
            al = f"{d['auc_lp']:.2f}" if d.get("auc_lp") is not None else "-"
            zl = f"{d['zone_lp']:.0f}" if d.get("zone_lp") is not None else "-"
            lines.append(f"| {jn} | {d['st']:.0f} | {d['it']:.0f} | {d['sep']:+.0f} | {a} | {d['p_st']:.0f} / {d['p_it']:.0f} | "
                         f"{d['zone_st']:.0f} / {d['zone_it']:.0f} | {al} | {zl} |")
        lines.append("")
    diffs = [("K1", "K0b", "clarification itself"), ("K0b", "K0", "earlier side-talk, talked through"), ("K2", "K0", "a \"yes\" clarification")]
    diffs = [d for d in diffs if d[0] in conds and d[1] in conds]
    for key, label in (("sep", "Sep"), ("auc", "AUC")):
        lines += [f"## {label} per condition and what each step adds", "",
                  "| judge | " + " | ".join(f"{label} {c}" for c in conds) + " | " + " | ".join(f"{a}−{b} ({w})" for a, b, w in diffs) + " |",
                  "|---|" + "---|" * (len(conds) + len(diffs))]
        means = defaultdict(list)
        fmt = (lambda v: f"{v:+.0f}") if key == "sep" else (lambda v: f"{v:.2f}")
        dfmt = (lambda v: f"{v:+.0f}") if key == "sep" else (lambda v: f"{v:+.2f}")
        for jn in judges:
            cells = []
            for c in conds:
                v = stats.get((jn, c), {}).get(key)
                cells.append(fmt(v) if v is not None else "-")
                if v is not None:
                    means[c].append(v)
            for a, b, _ in diffs:
                va, vb = stats.get((jn, a), {}).get(key), stats.get((jn, b), {}).get(key)
                if va is not None and vb is not None:
                    cells.append(dfmt(va - vb))
                    means[(a, b)].append(va - vb)
                else:
                    cells.append("-")
            lines.append(f"| {jn} | " + " | ".join(cells) + " |")
        cells = [fmt(sum(means[c]) / len(means[c])) if means[c] else "-" for c in conds]
        cells += [dfmt(sum(means[(a, b)]) / len(means[(a, b)])) if means[(a, b)] else "-" for a, b, _ in diffs]
        lines += [f"| mean of judges | " + " | ".join(cells) + " |"]
        for gname, glabel in (("large", "mean, large judges"), ("small", "mean, <=9B judges")):
            gj = [jn for jn in judges if groups.get(jn) == gname]
            if not gj:
                continue
            cells = []
            for c in conds:
                vs = [stats[(jn, c)][key] for jn in gj if (jn, c) in stats and stats[(jn, c)][key] is not None]
                cells.append(fmt(sum(vs) / len(vs)) if vs else "-")
            for a, b, _ in diffs:
                vs = [stats[(jn, a)][key] - stats[(jn, b)][key] for jn in gj
                      if (jn, a) in stats and (jn, b) in stats and stats[(jn, a)][key] is not None and stats[(jn, b)][key] is not None]
                cells.append(dfmt(sum(vs) / len(vs)) if vs else "-")
            lines.append(f"| {glabel} ({', '.join(gj)}) | " + " | ".join(cells) + " |")
        lines.append("")
    # K2's first event ("Sorry, could you say that again?") resembles the 36 interruption lines that are themselves repeat
    # requests; report the interruption side of every condition split by that type so the overlap can be seen
    import re
    rep = re.compile(r"\b(repeat|again|say that|rephrase|didn't catch|missed that|once more|come again)\b", re.I)
    lines += ["## Interruption items by type: repeat requests vs the rest (addressed %)", "",
              "A repeat-type interruption shares its wording with K2's first event, so the K2 column of that row is the cell to watch.", "",
              "| judge | " + " | ".join(f"{c} repeat / other" for c in conds) + " |", "|---|" + "---|" * len(conds)]
    for jn in judges:
        cells = []
        for cond in conds:
            sub = [r for r in rows if r["judge"] == jn and r["cond"] == cond and r["kind"] == "plain_interrupt"]
            a = [r for r in sub if rep.search(r["test"])]
            b = [r for r in sub if not rep.search(r["test"])]
            f = lambda rs: f"{100 * sum(r['decision'] == 'addressed' for r in rs) / len(rs):.0f}" if rs else "-"
            cells.append(f"{f(a)} / {f(b)} (n {len(a)} / {len(b)})")
        lines.append(f"| {jn} | " + " | ".join(cells) + " |")
    lines.append("")
    text = "\n".join(lines) + "\n"
    print(text)
    if md_out:
        md_out.write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=os.path.expanduser("~/scratch/ece6256/synth/events/test_v0.jsonl"))
    ap.add_argument("--index", nargs="+", default=[os.path.expanduser("~/scratch/ece6256/data/behavior_sd/index/test.jsonl")])
    ap.add_argument("--clips", default=os.path.expanduser("~/scratch/ece6256/synth/results/fdb_test_v0_clips.csv"))
    ap.add_argument("--config", default=os.path.expanduser("~/scratch/ece6256/synth/configs/judges.json"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cond", default="K1", choices=CONDS)
    ap.add_argument("--judges", nargs="+", default=["all"])
    ap.add_argument("--n_ctx", type=int, default=8, help="dialogue turns before the test, question included")
    ap.add_argument("--prompt", default="threeway", choices=list(PROMPTS), help="threeway: addressed / not / ask + reason; binary: addressed + probability")
    ap.add_argument("--ask_zone", default="30,70", help="binary aggregate: probabilities counted as the should-ask zone")
    ap.add_argument("--limit_events", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--md", default=None)
    ap.add_argument("--env_file", default=os.path.expanduser("~/scratch/ece6256/configs/judges.env"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        if args.prompt == "binary":
            lo, hi = (int(v) for v in args.ask_zone.split(","))
            aggregate_binary(out_dir, Path(args.md) if args.md else None, lo, hi)
        else:
            aggregate(out_dir, Path(args.md) if args.md else None)
        return
    load_env_file(Path(args.env_file))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    judges = [j for j in cfg["judges"] if "all" in args.judges or j["name"] in args.judges]
    items = build_items(args.events, args.index, args.clips, args.n_ctx)
    print(f"{len(items)} items from {len(items) // 2} events")
    for j in judges:
        run_judge(j, args.cond, items, out_dir, args.limit_events, args.dry_run, args.prompt)


if __name__ == "__main__":
    main()
