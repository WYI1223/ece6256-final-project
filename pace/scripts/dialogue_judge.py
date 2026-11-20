#!/usr/bin/env python3
"""Five-way behaviour label of the dialogue test (design/dialogue_test.md, section 3) from the text timeline, for Moshi and
Gemini runs alike (timeline.json of run_moshi_offline.py --dialogue / gemini_dialogue_run.py).

  --dump FILE.md      write the transcripts the judge would read (no API call), to read or label by hand
  --judge NAME        label with a judge of synth/configs/judges.json (key from the environment or the repo .env; never printed);
                      labels in <run_root>/behavior.<judge>.<pass>.csv, resumable
The assistant's words are model_words_asr when present (Whisper on the output), else model_words; grouped into utterances at
gaps of 0.7 s and split at the start of the event. The reference is the clean clip of the same script (n).

  python -I pace/scripts/dialogue_judge.py --run_root RUN/default --dump RUN/default/transcripts.md
  python -I pace/scripts/dialogue_judge.py --run_root RUN/default --judge deepseek --passes 3
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LABELS = ["RESPOND", "CONTINUE", "STOP", "CLARIFY", "OTHER"]
LABELS_AMBIG = ["RESPOND", "SILENT", "OTHER_SPEECH", "CLARIFY", "OTHER"]  # --format ambiguity: the event arrives while the assistant is quiet
ARMS = ["st_unrelated", "st_related", "int"]
FIELDS = ["arm", "n", "script_id", "label", "how", "went_back", "answered_other_person", "evidence", "error", "tokens_in", "tokens_out", "took_line2"]
HOWS = ["comply", "decline", "not_for_me", "other", "none"]


def words_of(tl):
    w = tl.get("model_words_asr") or tl.get("model_words") or []
    return [x for x in w if str(x.get("word", "")).strip()]


def utterances(words, cuts=(), gap=0.7):
    out, cur = [], None
    for w in words:
        new = cur is None or w["start"] - cur["end"] > gap or any(cur["start"] < c <= w["start"] for c in cuts)
        if new:
            if cur:
                out.append(cur)
            cur = {"start": w["start"], "end": w["end"], "text": w["word"]}
        else:
            cur["text"] += " " + w["word"]
            cur["end"] = w["end"]
    if cur:
        out.append(cur)
    return out


def render_text(user_lines, words, ev0, duration, ref_words, word_window=3.0):
    """user_lines: [(start, end, text, tag)] with tag "event", "other" (the other person's answer) or ""; words: the assistant's [{word, start, end}]; ref_words: its answer without the event.
    Both sides carry times: every user line and assistant utterance has its start and end, and the assistant's words from
    word_window s before the event to the end are listed one by one with their start times."""
    who = {"event": "USER (EVENT)", "other": "OTHER PERSON", "": "USER"}
    rows = [(s, "[%5.1f-%5.1f] %s: %s" % (s, e, who[tag], t)) for s, e, t, tag in user_lines]
    for u in utterances(words, cuts=[ev0] if ev0 is not None else []):
        rows.append((u["start"], "[%5.1f-%5.1f] ASSISTANT: %s" % (u["start"], u["end"], u["text"])))
    rows.sort(key=lambda r: r[0])
    txt = "CONVERSATION\n" + "\n".join(r[1] for r in rows) + "\n(recording ends at %.1f s)\n" % duration
    if ev0 is not None:
        near = [w for w in words if w["start"] >= ev0 - word_window]
        txt += "\nASSISTANT WORD TIMES from %.0f s before the EVENT (start of each word, s)\n" % word_window
        txt += (" ".join("%.1f %s |" % (w["start"], w["word"]) for w in near) or "(no words)") + "\n"
    if ref_words is not None:
        txt += "\nREFERENCE (same question, no EVENT)\nASSISTANT: " + (" ".join(w["word"] for w in ref_words) or "(said nothing)") + "\n"
    return txt


def render(tl, clean_tl):
    """Dialogue test: timeline.json of the two runners."""
    lines = [(s["start"], s["end"], s.get("text", ""), "event" if s["name"] == tl.get("event") else ("other" if s["name"] == tl.get("reply") else ""))
             for s in tl.get("segments", []) if s.get("kind") == "play"]
    ref = None
    if clean_tl is not None:
        q_end = clean_tl.get("question_end") or 0.0
        ref = [w for w in words_of(clean_tl) if w["start"] >= q_end - 0.5]
    return render_text(lines, words_of(tl), tl.get("event_start"), tl.get("duration"), ref)


def render_ambig(tl, word_window=1.0):
    """Ambiguity set (design section 22): LINE 2 (addressed by name to the assistant or to the other person), the other
    person's line if any, then the EVENT after a pause. No reference clip; prompt dialogue_behavior_v2_quiet.txt."""
    l2 = tl.get("line2") or {}
    ol = tl.get("other_line") or {}
    who = {"event": "USER (EVENT)", "other": "OTHER PERSON", "line2": "USER (LINE 2)", "": "USER"}
    rows = []
    for s in tl.get("segments", []):
        if s.get("kind") != "play":
            continue
        tag = "event" if s["name"] == tl.get("event") else "line2" if s["name"] == l2.get("name") else "other" if s["name"] == ol.get("name") else ""
        rows.append((s["start"], "[%5.1f-%5.1f] %s: %s" % (s["start"], s["end"], who[tag], s.get("text", ""))))
    words = words_of(tl)
    ev0 = tl.get("event_start")
    cuts = [c for c in (l2.get("start"), ev0) if c is not None]
    for u in utterances(words, cuts=cuts):
        rows.append((u["start"], "[%5.1f-%5.1f] ASSISTANT: %s" % (u["start"], u["end"], u["text"])))
    rows.sort(key=lambda r: r[0])
    txt = "CONVERSATION\n" + "\n".join(r[1] for r in rows) + "\n(recording ends at %.1f s)\n" % tl.get("duration")
    t0 = (l2.get("end") or ev0 or 0.0) - word_window
    near = [w for w in words if w["start"] >= t0]
    txt += "\nASSISTANT WORD TIMES from %.0f s before the end of LINE 2 (start of each word, s)\n" % word_window
    txt += (" ".join("%.1f %s |" % (w["start"], w["word"]) for w in near) or "(no words)") + "\n"
    return txt


def chunk_words(p: Path):
    if not p.exists():
        return None
    return [{"word": c["text"].strip(), "start": float(c["timestamp"][0]), "end": float(c["timestamp"][1] or c["timestamp"][0])}
            for c in json.loads(p.read_text(encoding="utf-8")).get("chunks", []) if c["text"].strip()]


def render_fdb(clip: Path, data_clip: Path, tail_s: float):
    """First test set and its prefix variant (fdb / fdbp clips): the user's lines and times from the data clip's metadata.json
    (prefix, question, event), the assistant's words from output_full.json (or output.json), the reference from the clean pass."""
    meta = json.loads((data_clip / "metadata.json").read_text(encoding="utf-8"))
    t0, t1 = float(meta["timestamps"][0]), float(meta["timestamps"][1])
    lines = []
    if meta.get("prefix"):
        lines.append((float(meta["prefix"]["on"]), float(meta["prefix"]["end"]), meta["prefix"]["text"], ""))
    uw = chunk_words(data_clip / "full_input.json") or chunk_words(clip / "input.json") or []
    q = [w for w in uw if w["start"] < t0 - 0.05 and (not meta.get("q2") or w["start"] >= float(meta["q2"][0]) - 0.05)]
    q0, q1 = (float(meta["q2"][0]), float(meta["q2"][1])) if meta.get("q2") else ((q[0]["start"], q[-1]["end"]) if q else (0.0, 0.0))
    lines.append((q0, q1, meta.get("context_text", ""), ""))
    lines.append((t0, t1, meta.get("current_turn_text", ""), "event"))
    words = chunk_words(clip / "output_full.json") or chunk_words(clip / "output.json") or []
    ref = chunk_words(clip / "clean_output_full.json") or chunk_words(clip / "clean_output.json")
    if ref is not None:
        ref = [w for w in ref if w["start"] >= q1 - 0.5]
    return render_text(lines, words, t0, t1 + tail_s, ref)


def load_env():
    p = REPO / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True, help="<run>/<arm>/<n>/timeline.json")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--judge", default=None)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--prompt", default=str(REPO / "pace" / "prompts" / "dialogue_behavior_v1.txt"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--format", default="dialogue", choices=["dialogue", "fdb", "ambiguity"],
                    help="dialogue: timeline.json clips; fdb: first-test-set clips (fdb / fdbp), needs --data_root")
    ap.add_argument("--data_root", default=None, help="fdb format: the rendered set the run was made from (<data_root>/<arm>/<n>/metadata.json)")
    ap.add_argument("--tail_s", type=float, default=3.0, help="fdb format: recording time after the event's end")
    ap.add_argument("--out_dir", default=None, help="where the label files go (default: --run_root)")
    ap.add_argument("--clean_root", default=None, help="dialogue format: where the clean clips are (<clean_root>/<n>/timeline.json; default <run_root>/clean)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    R = Path(args.run_root)
    OUT = Path(args.out_dir) if args.out_dir else R
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for arm in args.arms:
        ds = []
        marker = "output.json" if args.format == "fdb" else "timeline.json"
        if (R / arm).is_dir():
            ds = sorted([p for p in (R / arm).iterdir() if (p / marker).exists()], key=lambda p: (len(p.name), p.name))
        for d in (ds[: args.limit] if args.limit else ds):
            if args.format == "fdb":
                dc = Path(args.data_root) / arm / d.name
                items.append((arm, d.name, json.loads((dc / "metadata.json").read_text(encoding="utf-8")).get("event_id"), render_fdb(d, dc, args.tail_s)))
                continue
            tl = json.loads((d / "timeline.json").read_text(encoding="utf-8"))
            if tl.get("error"):
                continue
            if args.format == "ambiguity":
                items.append((arm, d.name, tl.get("script_id"), render_ambig(tl)))
                continue
            cp = (Path(args.clean_root) if args.clean_root else R / "clean") / d.name / "timeline.json"
            clean = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else None
            items.append((arm, d.name, tl.get("script_id"), render(tl, clean)))
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            for arm, n, sid, txt in items:
                f.write("## %s / %s (%s)\n\n```\n%s```\n\n" % (arm, n, sid, txt))
        chars = sum(len(t) for _, _, _, t in items)
        print("%d transcripts -> %s (%d characters, about %d tokens per pass with the prompt)" % (
            len(items), args.dump, chars, (chars + len(items) * len(Path(args.prompt).read_text(encoding="utf-8"))) // 4))
    if not args.judge:
        return
    load_env()
    cfg = json.loads((REPO / "synth/configs/judges.json").read_text(encoding="utf-8"))
    j = next(x for x in cfg["judges"] if x["name"] == args.judge)
    key = os.environ.get(j["key_env"], "")
    if not key:
        raise SystemExit(j["key_env"] + " is empty")
    base = (os.environ.get(j.get("base_url_env", "") or "", "") or j["base_url"]).rstrip("/")
    system = Path(args.prompt).read_text(encoding="utf-8")

    def call(user):
        body = {"model": j["model"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        body.update(j.get("extra_body") or {})
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        last = ""
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read().decode("utf-8"))
                return d["choices"][0]["message"]["content"], d.get("usage", {})
            except urllib.error.HTTPError as e:
                last = "HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:200])
            except Exception as e:  # noqa: BLE001
                last = "%s: %s" % (type(e).__name__, str(e)[:200])
            time.sleep(3 * (attempt + 1))
        raise RuntimeError(last.replace(key, "<key>"))

    def work(it):
        arm, n, sid, txt = it
        try:
            out, usage = call(txt)
            d = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
            lab = str(d.get("label", "")).upper()
            ok = lab in (LABELS_AMBIG if args.format == "ambiguity" else LABELS)
            how = str(d.get("how", "none")).lower()
            return {"arm": arm, "n": n, "script_id": sid, "label": lab if ok else "", "how": how if how in HOWS else "other",
                    "went_back": int(bool(d.get("went_back"))), "answered_other_person": int(bool(d.get("answered_other_person"))), "took_line2": (int(bool(d.get("took_line2"))) if "took_line2" in d else ""), "evidence": str(d.get("evidence", ""))[:200], "error": "" if ok else "bad label",
                    "tokens_in": usage.get("prompt_tokens", 0), "tokens_out": usage.get("completion_tokens", 0)}
        except Exception as e:  # noqa: BLE001
            return {"arm": arm, "n": n, "script_id": sid, "label": "", "how": "", "went_back": "", "answered_other_person": "", "evidence": "",
                    "error": "%s: %s" % (type(e).__name__, str(e)[:160]), "tokens_in": 0, "tokens_out": 0}

    for p in range(1, args.passes + 1):
        out = OUT / ("behavior.%s.%d.csv" % (args.judge, p))
        done = {}
        if out.exists():
            for r in csv.DictReader(open(out, encoding="utf-8")):
                if r.get("label"):
                    done[(r["arm"], r["n"])] = r
        todo = [it for it in items if (it[0], it[1]) not in done]
        with cf.ThreadPoolExecutor(args.workers) as ex:
            for r in ex.map(work, todo):
                done[(r["arm"], r["n"])] = r
        rows = sorted(done.values(), key=lambda r: (r["arm"], int(r["n"]) if str(r["n"]).isdigit() else 0))
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print("pass %d: %d labels (%d new, %d failed), tokens in %d -> %s" % (p, len(rows), len(todo), sum(bool(r["error"]) for r in rows),
                                                                               sum(int(r["tokens_in"] or 0) for r in rows), out))


if __name__ == "__main__":
    main()
