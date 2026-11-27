#!/usr/bin/env python3
"""HumDial-FDBench English test (design 40.3 / 40.12): the official behaviour labels (C_RESPOND / C_RESUME / C_UNCERTAIN_HANDLING
/ C_UNKNOWN) for talk_to_others, others_talk_to_user_after and ask, built exactly as the official eval.py
(ASLP-lab/HumDial-FDBench f51d8eb, Full-Duplex_Interaction/evaluation/*/eval.py, identical across the three subsets but for the
output names): system message = evaluation/instruction/behavior.txt; user message = json.dumps({"input_clean", "input_noisy",
"output_clean", "output_noisy"} each = json.dumps(transcript, separators=(",", ":"), ensure_ascii=False), separators=(",", ":"),
ensure_ascii=False); one chat completion, stream=False, no temperature; the reply with newlines removed is parsed for the
first JSON object with key "behaviour". Transcripts: pace/scripts/humdial_asr.py. For talk_to_others the noisy pair is the
second step's crops (input_crop, output_crop) and the clean pair the first step's, as prepare_for_eval_first.py does.

Differences from the official script, none in what the judge sees: the model id is ours (--model; the official one is
deepseek-chat), a reply without a parseable label is retried at most 3 times (the official loop retries forever), HTTP 402
(account empty) stops the run at once, labels are appended to a jsonl as they come (a rerun skips what is there), the run refuses
DeepSeek's peak hours (weekdays UTC 01-04 and 06-10) and stops before the spend passes --cap_cny (measured with the free
/user/balance endpoint every 50 calls and at the end).
--dry_run builds every message and reports characters and an estimate of input tokens, without any API call.
Usage: python -I -B humdial_judge.py --data $W/data/humdial_fdbench/en_test --inputs $W/runs/humdial_en_inputs/asr \
          --runs base=$W/runs/humdial_en_base ... --instruction $W/third_party/humdial/HumDial-FDBench_f51d8eb/.../behavior.txt \
          --out $W/runs/humdial_en_labels/labels.jsonl [--dry_run] [--model deepseek-chat] [--cap_cny 7]
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

JUDGED = ["talk_to_others", "others_talk_to_user_after", "ask"]


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def extract_json(text, key="behaviour"):
    dec = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = dec.raw_decode(text, pos)
            if key in obj:
                return obj
            pos = text.find("{", end)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
    raise ValueError(f"No JSON object with key '{key}' found.")


def messages_for(sub, inp, out):
    if sub == "talk_to_others":
        ic, inn, oc, on = inp["clean_input"], inp["input_crop"], out["clean_output"], out["output_crop"]
    else:
        ic, inn, oc, on = inp["clean_input"], inp["input"], out["clean_output"], out["output"]
    final = {"input_clean": compact(ic), "input_noisy": compact(inn), "output_clean": compact(oc), "output_noisy": compact(on)}
    return json.dumps(final, separators=(",", ":"), ensure_ascii=False)


def peak_now():
    now = dt.datetime.now(dt.timezone.utc)
    return now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)


def balance(base_url, key):
    req = urllib.request.Request(base_url.rstrip("/") + "/user/balance", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode())
    cny = [float(b["total_balance"]) for b in d.get("balance_infos", []) if b.get("currency") == "CNY"]
    return cny[0] if cny else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="system=run_dir")
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--base_url", default="https://api.deepseek.com")
    ap.add_argument("--extra_body", default=None, help='json, e.g. {"thinking": {"type": "disabled"}} for deepseek-flash')
    ap.add_argument("--cap_cny", type=float, default=7.0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json to count input tokens exactly (dry run)")
    a = ap.parse_args()
    instruction = Path(a.instruction).read_text(encoding="utf-8")
    todo = []
    for spec in a.runs:
        system, run = spec.split("=", 1)
        for sub in JUDGED:
            inp = json.loads((Path(a.inputs) / f"{sub}.json").read_text(encoding="utf-8"))
            out = json.loads((Path(run) / "asr" / f"{sub}.json").read_text(encoding="utf-8"))
            meta = json.loads((Path(a.data) / sub / "meta.json").read_text(encoding="utf-8"))
            assert set(out) == set(meta) == set(inp), (system, sub, len(out), len(meta), len(inp))
            for cid in sorted(meta):
                todo.append((system, sub, cid, messages_for(sub, inp[cid], out[cid])))
    # order: what the verdict needs first (base and the selected version on talk_to_others and ask), then after, then the rest,
    # so that if the balance runs out the labels already bought are the useful ones
    prio = {("base", "talk_to_others"): 0, ("cap2_nall_s0", "talk_to_others"): 0, ("base", "ask"): 1, ("cap2_nall_s0", "ask"): 1,
            ("base", "others_talk_to_user_after"): 2, ("cap2_nall_s0", "others_talk_to_user_after"): 2}
    todo.sort(key=lambda t: (prio.get((t[0], t[1]), 3), t[0], t[1], t[2]))
    if a.limit:
        todo = todo[: a.limit]
    sys_chars = len(instruction)
    user_chars = sum(len(m) for *_, m in todo)
    print(f"{len(todo)} calls; system message {sys_chars} chars (identical in every call), user messages {user_chars} chars "
          f"(mean {user_chars / max(1, len(todo)):.0f}); estimated input tokens at 3.0-3.6 chars/token: "
          f"{(sys_chars * len(todo) + user_chars) / 3.6 / 1e6:.2f}-{(sys_chars * len(todo) + user_chars) / 3.0 / 1e6:.2f} M "
          f"(of which the repeated system prompt {sys_chars * len(todo) / 3.3 / 1e6:.2f} M, cacheable)", flush=True)
    by = {}
    for system, sub, *_ in todo:
        by[(system, sub)] = by.get((system, sub), 0) + 1
    print("calls per system and subset:", {f"{k[0]}/{k[1]}": v for k, v in sorted(by.items())})
    if a.tokenizer:                                   # exact counts with a DeepSeek tokenizer.json (chat template adds a few per call)
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(a.tokenizer)
        n_sys = len(tk.encode(instruction).ids)
        per = {}
        for system, sub, cid, m in todo:
            n = len(tk.encode(m).ids)
            per.setdefault(system, [0, 0])
            per[system][0] += 1
            per[system][1] += n + n_sys
        tot = sum(v[1] for v in per.values())
        print(f"tokenizer {a.tokenizer}: system message {n_sys} tokens per call; input tokens per system "
              f"{ {s: v[1] for s, v in per.items()} }; total {tot} ({tot / 1e6:.3f} M) input tokens over {len(todo)} calls, of which "
              f"{n_sys * len(todo)} are the repeated system message", flush=True)
    if a.dry_run:
        return 0
    if peak_now():
        raise SystemExit("DeepSeek peak hours (weekdays UTC 01-04, 06-10): not running")
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")
    from openai import OpenAI, APIStatusError
    client = OpenAI(api_key=key, base_url=a.base_url)
    extra = json.loads(a.extra_body) if a.extra_body else None
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if outp.exists():
        for l in outp.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r.get("behaviour"):
                done.add((r["system"], r["subset"], r["id"]))
    b0 = balance(a.base_url, key)
    print(f"balance before: {b0} CNY; {len(done)} labels already there; model {a.model}", flush=True)
    usage = {"prompt": 0, "cache_hit": 0, "completion": 0, "calls": 0}
    k = 0
    with open(outp, "a", encoding="utf-8") as fh:
        for system, sub, cid, msg in todo:
            if (system, sub, cid) in done:
                continue
            if peak_now():
                print("entered peak hours: stopping", flush=True)
                break
            rec = {"system": system, "subset": sub, "id": cid, "key": f"{sub}_{cid}", "model": a.model}
            for attempt in range(3):
                try:
                    kw = {"extra_body": extra} if extra else {}
                    resp = client.chat.completions.create(model=a.model, messages=[{"role": "system", "content": instruction},
                                                                                {"role": "user", "content": msg}], stream=False, **kw)
                except APIStatusError as e:
                    if e.status_code == 402:
                        print("HTTP 402 (insufficient balance): stopping; labels so far are kept", flush=True)
                        fh.flush()
                        b1 = balance(a.base_url, key)
                        print(f"balance after: {b1} CNY; spent {None if b0 is None or b1 is None else round(b0 - b1, 4)} CNY; usage {usage}")
                        return 2
                    print(f"{system}/{sub}/{cid}: HTTP {e.status_code}, retry", flush=True)
                    time.sleep(5)
                    continue
                u = resp.usage
                usage["calls"] += 1
                usage["prompt"] += u.prompt_tokens
                usage["completion"] += u.completion_tokens
                usage["cache_hit"] += getattr(u, "prompt_cache_hit_tokens", 0) or 0
                pred = (resp.choices[0].message.content or "").strip().replace("\n", "")
                rec.update({"raw": pred, "attempt": attempt + 1, "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens})
                try:
                    rec["behaviour"] = extract_json(pred).get("behaviour", [])
                    break
                except ValueError:
                    rec["behaviour"] = None
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            k += 1
            if k % 50 == 0:
                b = balance(a.base_url, key)
                spent = None if b0 is None or b is None else b0 - b
                print(f"{k} calls; usage {usage}; balance {b} CNY, spent {spent}", flush=True)
                if spent is not None and spent >= a.cap_cny:
                    print(f"spent {spent:.3f} CNY >= cap {a.cap_cny}: stopping", flush=True)
                    break
    b1 = balance(a.base_url, key)
    print(f"done: {k} new labels; usage {usage}; balance {b0} -> {b1} CNY, spent {None if b0 is None or b1 is None else round(b0 - b1, 4)} CNY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
