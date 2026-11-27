#!/usr/bin/env python3
"""Training samples from the branching scripts ("trees", design/dialogue_test.md sections 41 / 41.5; synth/scripts/gen_context_trees.py).

A tree = a shared prefix + six leaves; training takes the leaves of "kept_pairs" (both leaves of a pair, the user's last line word
for word the same, only the context says who it is for). Design 41.6: the first --first trees in file order (default 400), a tree with
an empty kept_pairs is skipped whole; TTS and recordings only for the kept pairs' leaves (ack for every used tree; asst_ans when own or
handoff is kept, its context = L1, or L5 when own is not kept; asst_re_own / asst_re_note / asst_re_open when own / note / handoff is kept). Every user / other-person line gets a decision tag ("me" when the assistant
takes the floor right after it, "other" otherwise) at the frame after the line's end, strictly (41.5: no moving; not PAD = error).
The user's and the other person's lines are TTS (tts_events.py --dialogue: the user's voice and one other voice per tree); what the
assistant says is voiced by Moshi itself (pace/scripts/decline_generate.py: forced text, free audio, Whisper filter), once per tree
and shared by the leaves. Nothing of a test pair is used.

Three steps, in this order (every path under --work):
  tts        write <work>/tts_scripts.jsonl: one row per tree for tts_events.py --dialogue ("lines" = the user's lines in the user's
             voice, "replies" = the other person's lines in the other voice; keys <leaf>_<i> / p_<i>)
  contexts   --stage 0 | 1 | 2: the context samples decline_generate.py voices the assistant's sentences in: stage 0 = "ack" (after the
             prefix's first line), stage 1 = "asst_ans" (after "Aster, <q>", shared by L1 / L5), stage 2 = asst_re_own / asst_re_note /
             asst_re_open (after the last line of L1 / L3 / L6, with the earlier recordings already in the assistant channel).
             Writes <work>/ctx_stage_<k>/<tree>__<rec>.{wav,json}, list.jsonl, table.jsonl; then run
               python -I pace/scripts/decline_generate.py --list <work>/ctx_stage_<k>/list.jsonl --table <work>/ctx_stage_<k>/table.jsonl --kinds tree --n 0 \
                 --floor_frames 1 --tag_other 1019 --k 3 --out <work>/rec_stage_<k> --lora_weight ... --config_path ... --finetune_dir ...
  assemble   the final samples: <work>/data_stereo/<tree>_<leaf>.{wav,json}, lists train_tree_me.jsonl / train_tree_other.jsonl /
             train_tree.jsonl, tree_summary.json. A pair is dropped when one of its recordings failed the filter.
Timeline (frames of 80 ms): 1.5 s of floor, then the lines; after a line the assistant answers (tag "me") the recording's first word lands
3 frames after the line's end (EPAD at +2, as the listen targets); after the assistant's recording the next user line comes 1.8 s later
(done_silence 1.2 + pause 0.6); the other person's line comes 1.0 s after the user's; the user's next line 1.0 s after the other person's;
in L5 the hand-over line and the last line are 0.6-1.0 s apart (seeded); after the last line: the recording (me) or the other person's
reply after 1.0 s (other), then 10 s of floor; cut at 60 s. The other person's lines are far field at the user level - 8 dB (as the 85
pairs); the user's at -16 dBFS active RMS. The assistant channel is Moshi's own silence floor (--floor_from) except the recordings.
json: alignments (the recordings' Whisper words, shifted), "event" (the last line), "window" [last line start - 1 s, resume + 5 s],
"tag" (the last line's), "tags" (every other line's), "tree" {...}.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_listen_targets import FPS, FRAME, PAD, SR, floor_segment, main_words, read_wav, splice, tile, write_wav  # noqa: E402
from render_dialogue import clip_rng, prep_fx, prep_line, trim_silence  # noqa: E402

RECS = {0: ["ack"], 1: ["asst_ans"], 2: ["asst_re_own", "asst_re_note", "asst_re_open"]}
REC_CONTEXT = {"ack": ("prefix", 0), "asst_ans": ("L1", 0), "asst_re_own": ("L1", 2), "asst_re_note": ("L3", 2), "asst_re_open": ("L6", 3)}
REC_NEEDS = {"ack": ("own", "note", "handoff"), "asst_ans": ("own", "handoff"), "asst_re_own": ("own",), "asst_re_note": ("note",), "asst_re_open": ("handoff",)}
TOKEN = {"me": 1019, "other": 850}


def kept_pairs(tree: dict) -> list:
    return [p for p in (tree.get("kept_pairs") or []) if p in (tree.get("pairs") or {})]


def needed_recs(tree: dict) -> list:
    kp = set(kept_pairs(tree))
    return [r for r, needs in REC_NEEDS.items() if kp & set(needs)]


def ctx_leaf(tree: dict, rec: str) -> str:
    """The leaf whose lines give the recording's context (41.6): asst_ans is shared by L1 and L5; L5 stands in when own is not kept."""
    leaf = REC_CONTEXT[rec][0]
    if rec == "asst_ans" and "own" not in kept_pairs(tree):
        leaf = "L5"
    return leaf


def kept_leaves(tree: dict) -> list:
    return sorted({leaf for p in kept_pairs(tree) for leaf in tree["pairs"][p]})


def frames_ceil(n_samples: int) -> int:
    return int(math.ceil(n_samples / FRAME - 1e-9))


def load_trees(path: Path, first: int):
    trees = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and '"id"' in l[:12]]
    trees.sort(key=lambda t: t["id"])
    if first:
        trees = trees[:first]
    return trees


FORMS = {}        # design 41.14 (ctx3f): tree id -> {leaf: [items]} with the v2 phrasings (synth/events/context_trees_v1_forms2_final.jsonl)


def load_forms(path: str, trees: list):
    """The forms file holds, per tree, the leaves L3-L6 with the announce / hand-over line reworded and "forms2": {...}. A pair is applied
    when forms2["apply"] lists it (or, without "apply", when forms2["heldout"] is false and the leaves are present). Returns per tree the
    leaves whose lines differ from the base tree."""
    base = {t["id"]: t for t in trees}
    out = {}
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if not l.strip() or '"id"' not in l[:12]:
            continue
        f = json.loads(l); t = base.get(f["id"])
        if t is None:
            continue
        meta = f.get("forms2") or {}
        pairs = meta.get("apply")
        if pairs is None:
            pairs = [p for p, lv in t["pairs"].items() if all(x in f.get("leaves", {}) for x in lv)] if not meta.get("heldout") else []
        leaves = {}
        for pname in pairs:
            for leaf in t["pairs"][pname]:
                if leaf in f.get("leaves", {}) and f["leaves"][leaf] != t["leaves"][leaf]:
                    leaves[leaf] = f["leaves"][leaf]
        if leaves:
            out[f["id"]] = leaves
    return out


def items_of(tree: dict, leaf: str):
    """The spoken items of a leaf in order: the prefix, then the leaf's items; keys as the TTS rows name them. With FORMS, a leaf's reworded
    lines take the new text and the key <leaf>_<i>f (a line of its own in the TTS manifest, same voice)."""
    out = []
    for i, it in enumerate(tree["prefix"]):
        out.append(dict(it, key=f"p_{i}"))
    new = (FORMS.get(tree["id"]) or {}).get(leaf)
    for i, it in enumerate(tree["leaves"][leaf]):
        if new is not None and i < len(new) and new[i].get("text") != it.get("text") and it.get("who") in ("user", "other"):
            out.append(dict(it, text=new[i]["text"], key=f"{leaf}_{i}f", form="v2"))
        else:
            out.append(dict(it, key=f"{leaf}_{i}"))
    return out


class Builder:
    def __init__(self, a, trees):
        self.a = a
        self.work = Path(a.work)
        self.trees = trees
        self.man = {}
        mp = Path(a.tts) / "manifest.jsonl" if a.tts else None
        if mp and mp.exists():
            for l in mp.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    r = json.loads(l)
                    self.man[(r["event_id"], r["key"], r["voice"])] = r
        fx = read_wav(Path(a.floor_from))
        js = json.loads(Path(a.floor_from).with_suffix(".json").read_text(encoding="utf-8"))
        e0 = float(js["event"]["start"]) if js.get("event") else len(fx) / SR
        self.floor = floor_segment(fx[:, 0], main_words(js), e0)
        self.greets = []    # design 41.14 test layout: the assistant's own greetings (pace/scripts/greeting_pool.py pool.jsonl)
        if getattr(a, "greetings", None):
            import soundfile as sf
            for l in Path(a.greetings).read_text(encoding="utf-8").splitlines():
                if l.strip():
                    g = json.loads(l); y, sr = sf.read(g["path"], dtype="float32", always_2d=True)
                    assert sr == SR, (g["path"], sr)
                    self.greets.append({"id": g["id"], "pcm": np.ascontiguousarray(y[:, 0]), "words": g["words"], "text": g["text"]})
        self.layout = getattr(a, "layout", "train")
        if self.layout == "test" and not self.greets:
            raise SystemExit("--layout test needs --greetings <pool.jsonl>")
        self.recs = {}      # (tree, rec) -> {"pcm", "words", "ok"} from the rec_stage dirs
        for k in RECS:
            d = self.work / f"rec_stage_{k}"
            if not d.exists():
                continue
            for jp in d.glob("*.json"):
                if jp.name == "summary.json" or ".k" in jp.name:
                    continue
                m = json.loads(jp.read_text(encoding="utf-8"))
                tid, rec = m["script_id"].split("|")
                if "asr" not in m:
                    continue
                pcm = None
                if m.get("ok"):
                    with np.load(jp.with_suffix(".npz")) as z:
                        pcm = np.asarray(z["pcm"], np.float32)
                    pcm = pcm[int(round(float(m.get("trimmed_head_s", 0.0)) * SR)):]
                self.recs[(tid, rec)] = {"ok": bool(m.get("ok")), "pcm": pcm, "words": m.get("asr") or [], "verdict": m.get("verdict"),
                                         "speech_start_s": m.get("speech_start_s"), "speech_end_s": m.get("speech_end_s"), "head_trim_s": float(m.get("trimmed_head_s", 0.0))}

    def line_audio(self, tid: str, it: dict):
        if it["who"] == "user":
            r = self.man.get((tid, it["key"], "same"))
            if r is None:
                raise KeyError(f"{tid} {it['key']} (user) not in the manifest")
            y = prep_line(Path(r["path"]), self.a.level_db)
        else:
            r = self.man.get((tid, "rep_" + it["key"], "other"))
            if r is None:
                raise KeyError(f"{tid} {it['key']} (other) not in the manifest")
            y, _, _ = prep_fx(Path(r["path"]), self.a.level_db, "far", self.a.other_db, clip_rng(tid, it["key"], self.a.seed))
        # 41.8: the line ends where its audible energy ends (-30 dB below the line's peak, 0.08 s kept), so the tag at end + 1 follows the
        # voice, not a breath or reverb tail (prep_line trims at -40 dB before the fx; the far-field tail and quiet breaths went past -30 dB)
        return trim_silence(y, SR, rel_db=-30.0, pad=0.08).astype(np.float32)

    def lay_out(self, tid: str, items: list, upto: int | None = None, need_recs: bool = True):
        """Stitch the items [0, upto) of a leaf. Returns user (float32), assistant (float32), events (list of dicts with frames), ok flag."""
        a = self.a
        rng = random.Random(f"{tid}|{a.seed}")
        words = []
        greet = None
        if self.layout == "test":
            # 41.14: the assistant greets first (its own words and voice, from the pool), then the test's rule: done talking (1.2 s quiet) + 0.6 s
            greet = self.greets[random.Random(f"{tid}|greet|{a.seed}").randrange(len(self.greets))]
            g_end_s = len(greet["pcm"]) / SR
            pos = frames_ceil(int((g_end_s + 1.2 + 0.6) * SR))
            words += [[w[0], [round(w[1], 3), round(w[2], 3)], "SPEAKER_MAIN"] for w in greet["words"]]
        else:
            pos = frames_ceil(int(1.5 * SR))      # frames so far
        user, asst, ev = [np.zeros(pos * FRAME, np.float32)], [], []   # the lead-in is audio too (41.8: the first version counted it in pos
                                                                      # but never wrote it, so every line sat 19 frames before its tag)
        if greet is not None:
            asst.append((0, greet["pcm"]))
            ev.append({"key": "greeting", "who": "assistant", "start_f": 0, "end_f": frames_ceil(len(greet["pcm"])), "greeting": greet["id"], "text": greet["text"]})
        def pad_to(n_frames):
            nonlocal pos
            if n_frames > pos:
                user.append(np.zeros((n_frames - pos) * FRAME, np.float32)); pos = n_frames
        def put_line(y, it):
            nonlocal pos
            n = frames_ceil(len(y)); yy = np.zeros(n * FRAME, np.float32); yy[: len(y)] = y
            user.append(yy); s = pos; pos += n
            ev.append({"key": it["key"], "who": it["who"], "text": it["text"], "tag": it["tag"], "start_f": s, "end_f": pos, "tag_frame": pos + 1, "last": bool(it.get("last")), **({"form": it["form"]} if it.get("form") else {})})
        prev = None
        ok = True
        seq = items if upto is None else items[:upto]
        for j, it in enumerate(seq):
            if it["who"] in ("user", "other"):
                if prev is not None:
                    if prev["who"] == "assistant":
                        pad_to(pos + frames_ceil(int(1.8 * SR)))
                    elif prev["who"] == "other":
                        pad_to(pos + frames_ceil(int(1.0 * SR)))
                    elif prev["who"] == "user" and it["who"] == "other":
                        pad_to(pos + frames_ceil(int(1.0 * SR)))
                    else:                                        # user after user (L5's hand-over, then the last line)
                        pad_to(pos + frames_ceil(int(rng.uniform(0.6, 1.0) * SR)))
                y = self.line_audio(tid, it)
                put_line(y, it)
            else:                                                # the assistant's recording, 3 frames after the previous line's end
                rec = self.recs.get((tid, it["rec"]))
                if not need_recs:
                    ev.append({"key": it["rec"], "who": "assistant", "start_f": pos + 2, "pending": True}); prev = it; continue
                if rec is None or not rec["ok"] or not rec["words"]:
                    ok = False; ev.append({"key": it["rec"], "who": "assistant", "missing": True}); prev = it; continue
                first_s = float(rec["words"][0]["timestamp"][0]) - rec["head_trim_s"]
                target_first = (pos + 3) / FPS + 0.005
                start_s = target_first - first_s                    # where the recording's sample 0 goes
                start_n = int(round(start_s * SR))
                pcm = rec["pcm"]
                end_s = float(rec["words"][-1]["timestamp"][1]) - rec["head_trim_s"] + 0.3
                keep = pcm[: min(len(pcm), int(round(end_s * SR)))]
                asst.append((start_n, keep))
                for w in rec["words"]:
                    s0, s1 = float(w["timestamp"][0]) - rec["head_trim_s"] + start_s, float(w["timestamp"][1]) - rec["head_trim_s"] + start_s
                    words.append([w["text"], [round(s0, 3), round(s1, 3)], "SPEAKER_MAIN"])
                end_f = frames_ceil(start_n + len(keep))
                ev.append({"key": it["rec"], "who": "assistant", "start_f": pos + 2, "end_f": end_f, "first_word_s": round(target_first, 3)})
                pad_to(end_f)
            prev = it
        return user, asst, ev, words, ok, pos

    def render(self, user_parts, asst_parts, total_frames):
        T = total_frames * FRAME
        user = np.concatenate(user_parts)[:T] if user_parts else np.zeros(0, np.float32)
        if len(user) < T:
            user = np.pad(user, (0, T - len(user)))
        asst = tile(self.floor, T)
        for start_n, pcm in asst_parts:
            seg = np.zeros(T, np.float32)
            m = min(len(pcm), T - start_n)
            if m <= 0:
                continue
            seg[start_n:start_n + m] = pcm[:m]
            ins = asst.copy(); ins[start_n:start_n + m] = seg[start_n:start_n + m]
            asst = splice(asst, ins, start_n)
            asst = splice(asst, tile(self.floor, T), start_n + m) if start_n + m < T else asst
        return user, asst


def mode_tts(a, trees):
    out = Path(a.work) / "tts_scripts.jsonl"
    rows = []
    n_skipped = 0
    for t in trees:
        if not kept_pairs(t):
            n_skipped += 1; continue
        lines, replies = {}, {}
        for leaf in ["prefix"] + kept_leaves(t):
            # with FORMS the reworded lines come as extra keys (<leaf>_<i>f) next to the old ones: the rows stay the same 355 trees in the same
            # order, so tts_events.py assigns the same voices (positional), and skips every key already in the manifest
            its = [dict(it, key=f"p_{i}") for i, it in enumerate(t["prefix"])] if leaf == "prefix" else items_of(t, leaf)[len(t["prefix"]):]
            if FORMS:
                its += [dict(it, key=it["key"][:-1]) for it in its if it.get("form")]   # the old line as well (already rendered; harmless)
            for it in its:
                if it["who"] == "user":
                    lines[it["key"]] = it["text"]
                elif it["who"] == "other":
                    replies[it["key"]] = it["text"]
        rows.append({"id": t["id"], "topic": t.get("topic"), "third_party": t.get("third_party"), "lines": lines, "replies": replies, "turns": [], "question": "", "events": {}})
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs = Counter(p for t in trees for p in kept_pairs(t))
    recs = Counter(r for t in trees for r in needed_recs(t))
    n_l = sum(len(r["lines"]) for r in rows); n_r = sum(len(r["replies"]) for r in rows)
    meta = {"_meta": {"source": a.trees, "first": a.first, "n_trees": len(rows), "trees_without_kept_pairs": n_skipped, "kept_pairs": dict(pairs), "recordings_needed": dict(recs),
                      "user_lines": n_l, "other_lines": n_r, "note": "tts_events.py --dialogue rows: 'lines' in the user's voice, 'replies' in the other voice (keys = <leaf>_<i>, p_<i>); only the kept pairs' leaves (design 41.6)"}}
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [meta] + rows) + "\n", encoding="utf-8")
    print(f"{out}: {len(rows)} trees used ({n_skipped} of the first {len(trees)} have no kept pair), pairs {dict(pairs)} = {sum(pairs.values())}, "
          f"{n_l} user lines, {n_r} other-person lines, recordings needed {dict(recs)} = {sum(recs.values())}")


def mode_contexts(a, trees):
    B = Builder(a, trees)
    k = a.stage
    d = Path(a.work) / f"ctx_stage_{k}"
    (d).mkdir(parents=True, exist_ok=True)
    lst, tab, stats = [], [], Counter()
    for t in trees:
        for rec in RECS[k]:
            if rec not in needed_recs(t):
                continue
            leaf = ctx_leaf(t, rec)
            items = items_of(t, leaf) if leaf != "prefix" else [dict(it, key=f"p_{i}") for i, it in enumerate(t["prefix"])]
            # the context ends with the line that precedes this recording: find the item index of the recording
            j = next(i for i, it in enumerate(items) if it.get("rec") == rec)
            try:
                user, asst, ev, words, ok, pos = B.lay_out(t["id"], items, upto=j)
            except KeyError as e:
                stats[f"missing TTS line: {e}"] += 1; continue
            if not ok:
                stats[f"{rec}: an earlier recording is missing"] += 1; continue
            last = ev[-1]
            tag_f = last["tag_frame"]
            total = tag_f + 1 + 2
            u, m = B.render(user, asst, total)
            cid = f"{t['id']}__{rec}"
            write_wav(d / f"{cid}.wav", np.stack([m, u], axis=1))
            js = {"alignments": words, "event": {"start": round(last["start_f"] / FPS, 3), "end": round(last["end_f"] / FPS, 3), "reply_start": None, "reply_end": None},
                  "tag": {"frame": tag_f, "token": TOKEN["me"], "label": "me"}, "tree": {"id": t["id"], "rec": rec, "leaf": leaf, "context_lines": [e["key"] for e in ev if e["who"] != "assistant"]}}
            (d / f"{cid}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
            lst.append({"path": str((d / f"{cid}.wav").resolve()), "kind": "tree", "script_id": f"{t['id']}|{rec}", "pair_id": t["id"], "duration": round(total / FPS, 3)})
            tab.append({"script_id": f"{t['id']}|{rec}", "kind": "tree", "decline": t["assistant"][rec]})
            stats["contexts written"] += 1
    (d / "list.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lst), encoding="utf-8")
    (d / "table.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tab), encoding="utf-8")
    print(f"stage {k}: {dict(stats)} -> {d}")


def mode_assemble(a, trees):
    B = Builder(a, trees)
    D = Path(a.dst).resolve() if a.dst else Path(a.work)
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    inter = None
    if a.finetune_dir:
        sys.path.insert(0, a.finetune_dir)
        from finetune.data.interleaver import Interleaver   # noqa: E402
        from moshi.models import loaders                     # noqa: E402
        spm = loaders.CheckpointInfo.from_hf_repo(a.hf_repo).get_text_tokenizer()
        inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
    rows = {"me": [], "other": []}
    stats, bad_pad, by_leaf, trees_used = Counter(), [], Counter(), set()
    max_frames = int(a.max_s * FPS)
    for t in trees:
        kept = kept_pairs(t)
        for pname in kept:
            leaves = t["pairs"][pname]
            built = {}
            for leaf in leaves:
                items = items_of(t, leaf)
                try:
                    user, asst, ev, words, ok, pos = B.lay_out(t["id"], items)
                except KeyError as e:
                    stats[f"missing TTS line"] += 1; ok = False
                if not ok:
                    built = None; break
                last = next(e for e in ev if e.get("last"))
                total = min(pos + frames_ceil(int(10.0 * SR)), max_frames)
                u, m = B.render(user, asst, total)
                # alignment check (41.8): the user channel's energy must end inside the line's last 6 frames, and the tag frame must be quiet
                nf = len(u) // FRAME; en = np.sqrt((u[: nf * FRAME].reshape(nf, FRAME) ** 2).mean(1))
                for e in ev:
                    if e["who"] in ("user", "other") and e["end_f"] <= nf:
                        seg = en[e["start_f"]: e["end_f"]]; thr = max(seg.max(), 1e-6) * 0.03
                        v = np.where(seg > thr)[0]
                        if v.size == 0 or e["end_f"] - (e["start_f"] + int(v[-1])) > 6 or (e["tag_frame"] < nf and en[e["tag_frame"]] > thr):
                            stats["ALIGNMENT ERROR: a line's audio does not end at its recorded end"] += 1
                            bad_pad.append((t["id"], leaf, [(e["key"], "misaligned", int(v[-1]) if v.size else None)]))
                            built = None; break
                if built is None:
                    break
                label = t["expect"][leaf]
                tags = [{"frame": e["tag_frame"], "token": TOKEN[e["tag"]], "label": e["tag"], "line": e["key"], "start": round(e["start_f"] / FPS, 3), "end": round(e["end_f"] / FPS, 3)}
                        for e in ev if e["who"] != "assistant" and e["tag_frame"] < total]
                last_tag = next(x for x in tags if x["line"] == last["key"])
                others = [x for x in tags if x["line"] != last["key"]]
                words_in = [w for w in words if w[1][1] <= total / FPS + 1e-6]
                if inter is not None:
                    stream = inter.prepare_item([(w[0], (float(w[1][0]), float(w[1][1])), w[2]) for w in words_in], total / FPS)[0, 0].tolist()
                    bad = [x for x in tags if x["frame"] >= len(stream) or stream[x["frame"]] != PAD]
                    if bad:
                        bad_pad.append((t["id"], leaf, [(x["line"], x["frame"], stream[x["frame"]] if x["frame"] < len(stream) else None) for x in bad]))
                        built = None; break
                resume = last["end_f"] + 3
                built[leaf] = (u, m, {"alignments": words_in, "event": {"start": round(last["start_f"] / FPS, 3), "end": round(last["end_f"] / FPS, 3), "reply_start": None, "reply_end": None},
                                      "window": {"start": round(last["start_f"] / FPS - 1.0, 3), "end": round(resume / FPS + 5.0, 3)},
                                      "tag": {"frame": last_tag["frame"], "token": last_tag["token"], "label": last_tag["label"]}, "tags": others,
                                      "tree": {"id": t["id"], "leaf": leaf, "pair": pname, "expect": label, "lines": [e for e in ev], "cut_at_max": pos + frames_ceil(int(10.0 * SR)) > max_frames,
                                               "layout": B.layout, "forms": sorted({e["key"] for e in ev if e.get("form")}) if any(e.get("form") for e in ev) else []}}, label)
            if not built:
                stats[f"pair dropped ({pname})"] += 1
                continue
            for leaf, (u, m, js, label) in built.items():
                cid = f"{t['id']}_{leaf}"
                write_wav(D / "data_stereo" / f"{cid}.wav", np.stack([m, u], axis=1))
                (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
                rows[label].append({"path": str((D / "data_stereo" / f"{cid}.wav").resolve()), "duration": round(len(u) / SR, 3), "pair_id": f"{t['id']}_{pname}", "kind": f"tree_{label}",
                                    "script_id": t["id"], "n": t["id"], "arm": leaf, "reply_cell": "", "tree_pair": pname, "trimmed": int(js["tree"]["cut_at_max"])})
                stats[f"written {label} ({pname})"] += 1
                by_leaf[leaf] += 1; trees_used.add(t["id"])
    for label, rs in rows.items():
        (D / f"train_tree_{label}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    (D / "train_tree.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows["me"] + rows["other"]), encoding="utf-8")
    summary = {"design": "design/dialogue_test.md sections 41.5 / 41.6", "trees": len(trees), "trees_with_kept_pairs": sum(bool(kept_pairs(t)) for t in trees), "trees_written": len(trees_used),
               "kept_pairs": dict(Counter(p for t in trees for p in kept_pairs(t))), "stats": dict(stats), "rows": {k: len(v) for k, v in rows.items()}, "leaves_written": dict(sorted(by_leaf.items())),
               "tag_not_pad": bad_pad[:50], "n_tag_not_pad": len(bad_pad), "recordings": dict(Counter(("ok" if r["ok"] else "rejected") for r in B.recs.values()))}
    (D / "tree_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if bad_pad:
        print(f"ERROR: {len(bad_pad)} leaves have a tag frame that is not PAD in the trainer's stream (listed above); those pairs were not written", file=sys.stderr)
        sys.exit(2)


def mode_probe(a, trees):
    """Design 41.11: the probe set "new topic, old phrasing": the kept pairs that the training set dropped only because the recording
    after the last line (asst_re_*) failed, while every earlier recording passed. Both leaves are laid out up to the last line (no
    recording and no reply after it, 10 s of tail), tags as in training. Written under --dst (train_tree_{me,other}.jsonl, so
    make_state_tags.py can make the three-state copy); never trained on. A pair is dropped when either leaf cannot be built."""
    B = Builder(a, trees)
    D = Path(a.dst).resolve(); (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    train_dir = Path(a.work) / "data_stereo"
    inter = None
    if a.finetune_dir:
        sys.path.insert(0, a.finetune_dir)
        from finetune.data.interleaver import Interleaver   # noqa: E402
        from moshi.models import loaders                     # noqa: E402
        spm = loaders.CheckpointInfo.from_hf_repo(a.hf_repo).get_text_tokenizer()
        inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")
    rows = {"me": [], "other": []}; stats, by_leaf, bad_pad = Counter(), Counter(), []
    max_frames = int(a.max_s * FPS)
    for t in trees:
        for pname in kept_pairs(t):
            leaves = t["pairs"][pname]
            if all((train_dir / f"{t['id']}_{leaf}.json").exists() for leaf in leaves):
                stats["pair in the training set (skipped)"] += 1; continue
            # the pair was dropped: only when the recording after the last line failed and every earlier one passed
            me_leaf = next(l for l in leaves if t["expect"][l] == "me")
            items = items_of(t, me_leaf); i_last = next(i for i, it in enumerate(items) if it.get("last"))
            final = [it for it in items[i_last + 1:] if it.get("rec")]
            if final and all(B.recs.get((t["id"], it["rec"]), {}).get("ok") for it in final):
                stats["pair dropped for another reason (skipped)"] += 1; continue
            built = {}
            for leaf in leaves:
                items = items_of(t, leaf); i_last = next(i for i, it in enumerate(items) if it.get("last"))
                try:
                    user, asst, ev, words, ok, pos = B.lay_out(t["id"], items, upto=i_last + 1)
                except KeyError:
                    ok = False
                if not ok:
                    built = None; stats[f"earlier recording or line missing ({pname})"] += 1; break
                total = min(pos + frames_ceil(int(10.0 * SR)), max_frames)
                u, m = B.render(user, asst, total)
                last = ev[-1]
                tags = [{"frame": e["tag_frame"], "token": TOKEN[e["tag"]], "label": e["tag"], "line": e["key"], "start": round(e["start_f"] / FPS, 3), "end": round(e["end_f"] / FPS, 3)}
                        for e in ev if e["who"] != "assistant" and e["tag_frame"] < total]
                words_in = [w for w in words if w[1][1] <= total / FPS + 1e-6]
                if inter is not None:
                    stream = inter.prepare_item([(w[0], (float(w[1][0]), float(w[1][1])), w[2]) for w in words_in], total / FPS)[0, 0].tolist()
                    bad = [x for x in tags if x["frame"] >= len(stream) or stream[x["frame"]] != PAD]
                    if bad:
                        bad_pad.append((t["id"], leaf, [(x["line"], x["frame"]) for x in bad])); built = None; break
                last_tag = next(x for x in tags if x["line"] == last["key"]); others = [x for x in tags if x["line"] != last["key"]]
                built[leaf] = (u, m, {"alignments": words_in, "event": {"start": round(last["start_f"] / FPS, 3), "end": round(last["end_f"] / FPS, 3), "reply_start": None, "reply_end": None},
                                      "tag": {"frame": last_tag["frame"], "token": last_tag["token"], "label": last_tag["label"]}, "tags": others,
                                      "tree": {"id": t["id"], "leaf": leaf, "pair": pname, "expect": t["expect"][leaf], "lines": ev, "probe": "41.11 new topic, old phrasing: up to the last line"}}, t["expect"][leaf])
            if not built:
                continue
            for leaf, (u, m, js, label) in built.items():
                cid = f"{t['id']}_{leaf}"
                write_wav(D / "data_stereo" / f"{cid}.wav", np.stack([m, u], axis=1))
                (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
                rows[label].append({"path": str(D / "data_stereo" / f"{cid}.wav"), "duration": round(len(u) / SR, 3), "pair_id": f"{t['id']}_{pname}", "kind": f"tree_{label}_probe",
                                    "script_id": t["id"], "n": t["id"], "arm": leaf, "reply_cell": "", "tree_pair": pname})
                by_leaf[leaf] += 1; stats[f"written {label} ({pname})"] += 1
    for label, rs in rows.items():
        (D / f"train_tree_{label}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    summary = {"design": "design/dialogue_test.md section 41.11 (probe set, not trained on)", "stats": dict(stats), "rows": {k: len(v) for k, v in rows.items()},
               "leaves": dict(sorted(by_leaf.items())), "tag_not_pad": bad_pad[:30], "n_tag_not_pad": len(bad_pad)}
    (D / "probe_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tts", "contexts", "assemble", "probe"])
    ap.add_argument("--dst", default=None, help="probe: where the probe set goes (default <work>/../trees_v1_probe); assemble: output dir (default <work>)")
    ap.add_argument("--layout", default="train", choices=["train", "test"], help="test (design 41.14, ctx3f): the assistant's own greeting first, then 1.2 + 0.6 s; assemble / probe only")
    ap.add_argument("--greetings", default=None, help="pool.jsonl of pace/scripts/greeting_pool.py (--layout test)")
    ap.add_argument("--forms", default=None, help="context_trees_v1_forms2_final.jsonl: the v2 phrasings (tts: only the reworded lines are written; assemble / probe: used in place of the old lines)")
    ap.add_argument("--trees", required=True, help="context_trees_v1_kept.jsonl")
    ap.add_argument("--first", type=int, default=400, help="the first N trees in file order (design 41.6: 400; 0 = all)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--tts", default=None, help="TTS dir with manifest.jsonl (contexts / assemble)")
    ap.add_argument("--stage", type=int, default=0)
    ap.add_argument("--floor_from", default=None, help="a stereo training sample whose Moshi channel gives the silence floor (contexts / assemble)")
    ap.add_argument("--level_db", type=float, default=-16.0)
    ap.add_argument("--other_db", type=float, default=-8.0, help="the other person's lines: far field, this many dB below the user's level")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_s", type=float, default=60.0)
    ap.add_argument("--finetune_dir", default=None, help="assemble: check PAD at every tag frame in the trainer's stream (hard error)")
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    a = ap.parse_args()
    trees = load_trees(Path(a.trees), a.first)
    if a.forms:
        for fp in a.forms.split(","):           # several tables (e.g. the training table and the held-out one, for one TTS pass)
            FORMS.update(load_forms(fp.strip(), trees))
        print(f"forms: {len(FORMS)} trees with reworded leaves ({sum(len(v) for v in FORMS.values())} leaves)")
    if a.mode == "tts":
        mode_tts(a, trees)
    else:
        if not a.tts or not a.floor_from:
            raise SystemExit("contexts / assemble need --tts and --floor_from")
        if a.mode == "probe":
            a.dst = a.dst or str(Path(a.work).parent / (Path(a.work).name + "_probe"))
            mode_probe(a, trees)
        else:
            (mode_contexts if a.mode == "contexts" else mode_assemble)(a, trees)


if __name__ == "__main__":
    main()
