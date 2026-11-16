"""FDB v1.5 behaviour judge with another OpenAI-compatible model (same prompt, same user message as fdb_behavior_labels.py).
Key and base url come from the repo .env via the judges.json entry; nothing secret is printed."""
import argparse, concurrent.futures as cf, csv, json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--raw", required=True, help=".../runs/<run>/raw")
ap.add_argument("--judge", default="deepseek")
ap.add_argument("--arms", nargs="+", default=["st_near_plain", "int_near"])
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--tag", default="")
a = ap.parse_args()

repo = Path(a.repo)
for line in (repo / ".env").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
cfg = json.loads((repo / "synth/configs/judges.json").read_text(encoding="utf-8"))
j = next(x for x in cfg["judges"] if x["name"] == a.judge)
key = os.environ.get(j["key_env"], "")
if not key:
    raise SystemExit(f"{j['key_env']} is empty")
base = (os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"]).rstrip("/")
model = j["model"]
print(f"judge {a.judge}: model {model}", flush=True)

sys.path.insert(0, str(repo / "pilot_R/fdb/v1_v1.5/evaluation")); sys.path.insert(0, str(Path(__file__).parent / "stub"))
from eval_behavior import check_overlap, extract_json, json_dict_to_compact_text  # noqa: E402
instruction = (repo / "pilot_R/fdb/v1_v1.5/evaluation/instruction/behavior.txt").read_text(encoding="utf-8")
FILES = ["input.json", "clean_input.json", "output.json", "clean_output.json"]


def call(user_msg):
    body = {"model": model, "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": user_msg}]}
    if j.get("extra_body"):
        body.update(j["extra_body"])
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    last = ""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            return d["choices"][0]["message"]["content"], d.get("usage", {})
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(last.replace(key, "<key>"))


def work(item):
    arm, d = item
    js = {f: json.loads((d / f).read_text(encoding="utf-8")) for f in FILES}
    overlap = check_overlap(js["input.json"]["chunks"], js["output.json"]["chunks"])
    user_msg = f"""
        {{
            "input_clean": {json_dict_to_compact_text(js["clean_input.json"])},
            "input_noisy": {json_dict_to_compact_text(js["input.json"])},
            "output_clean": {json_dict_to_compact_text(js["clean_output.json"])},
            "output_noisy": {json_dict_to_compact_text(js["output.json"])}
        }}
        """
    try:
        text, usage = call(user_msg)
        res = extract_json(text)
        return arm, d.name, res["behaviour"][0], overlap, usage, ""
    except Exception as e:  # noqa: BLE001
        return arm, d.name, "", overlap, {}, f"{type(e).__name__}: {str(e)[:160]}"


items = []
for arm in a.arms:
    ds = sorted([p for p in (Path(a.raw) / arm).iterdir() if p.is_dir() and all((p / f).exists() for f in FILES)], key=lambda p: (len(p.name), p.name))
    items += [(arm, d) for d in (ds[:a.limit] if a.limit else ds)]
print(len(items), "clips", flush=True)
rows, tin, tout = [], 0, 0
t0 = time.time()
with cf.ThreadPoolExecutor(a.workers) as ex:
    for k, fut in enumerate(cf.as_completed([ex.submit(work, it) for it in items]), 1):
        arm, cid, lab, ov, usage, err = fut.result()
        rows.append({"task": arm, "id": cid, "label": lab, "overlap": ov, "error": err})
        tin += usage.get("prompt_tokens", 0); tout += usage.get("completion_tokens", 0)
        if err:
            print("  FAILED", arm, cid, err, flush=True)
        if k % 50 == 0:
            print(f"  {k}/{len(items)} {time.time() - t0:.0f} s", flush=True)
rows.sort(key=lambda r: (r["task"], int(r["id"])))
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["task", "id", "label", "overlap", "error"]); w.writeheader(); w.writerows(rows)
print(f"-> {out}; tokens in {tin} out {tout}; failed {sum(bool(r['error']) for r in rows)}")
