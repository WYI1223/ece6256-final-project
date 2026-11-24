#!/usr/bin/env python3
"""Local viewer for the dialogue datasets and the labelling packs. Reads the data where it lies (read only) and serves it on
127.0.0.1 only; nothing is uploaded anywhere.

  python labeling/explorer/serve.py            # then open http://127.0.0.1:8770/
  python labeling/explorer/serve.py --port 8771

What it serves:
  /                      the entry page (static/index.html)
  /browse.html?ds=<key>  the dataset browser
  /api/datasets          the datasets of explorer_config.json (key, title, intro, summaries)
  /api/index?ds=<key>    the groups of a dataset (a script, a pair) and their variants (cells, arms, preference pairs)
  /api/sample?ds=<key>&id=<variant id>[&run=<i>]   one sample, normalised: lanes (audio + envelope), user lines,
                         word tracks of the assistant with frame numbers, the tag, bands, marks and shaded windows
  /audio?f=<root:path>[&ch=0|1]   a wav under one of the configured roots; ch picks one channel of a stereo file
                         (the training files are stereo: channel 0 = the assistant / target, channel 1 = the user)
  /packs/<name>/...      the labelling packs in labeling/<name>/ (pack_*), so the entry page can link them

Datasets are configured in explorer_config.json; each has a type with its own reader below (testset, listen, clean, dpo,
noans, ctx). Paths are written "tree:<rel>" or "repo:<rel>"; paths inside the jsonl lists that point at ICE
(/storage/.../ece6256/data/synth/...) are mapped onto tree/. New runs or datasets: add an entry to the config.

Standard library only.
"""
from __future__ import annotations

import argparse
import array
import io
import json
import re
import sys
import threading
import wave
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
LABELING = HERE.parent
CFG: dict = {}
ROOTS: dict[str, Path] = {}
FRAME_HZ = 12.5
ENV_HZ = 20
B36 = "0123456789abcdefghijklmnopqrstuvwxyz"
ICE = re.compile(r".*/ece6256/((?:data|runs)/.+)$")


# ---------------------------------------------------------------- paths
def resolve(token: str) -> Path:
    root, _, rel = token.partition(":")
    if root not in ROOTS:
        raise ValueError(f"unknown root in {token!r}")
    p = (ROOTS[root] / rel).resolve()
    p.relative_to(ROOTS[root])  # raises when the path leaves the root
    return p


def token_of(p: Path) -> str:
    p = p.resolve()
    for name, root in ROOTS.items():
        try:
            return f"{name}:{p.relative_to(root).as_posix()}"
        except ValueError:
            pass
    raise ValueError(f"{p} is outside the configured roots")


def ice_to_tree(path: str) -> Path:
    m = ICE.match(path.replace("\\", "/"))
    return (ROOTS["tree"] / m.group(1)) if m else Path(path)


def frame_of(t: float | None) -> int | None:
    return None if t is None else int(t * FRAME_HZ + 1e-6)


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def read_jsonl(p: Path) -> list:
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            row = json.loads(line)
            if "_meta" not in row:
                out.append(row)
    return out


# ---------------------------------------------------------------- audio
@lru_cache(maxsize=64)
def wav_info(path: str) -> tuple[int, int, float]:
    with wave.open(path, "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getnframes() / w.getframerate()


@lru_cache(maxsize=512)
def envelope(path: str, ch: int) -> str:
    """Peak envelope of one channel, ENV_HZ points per second, one base-36 digit each (sqrt-compressed)."""
    try:
        with wave.open(path, "rb") as w:
            sr, nch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
    except (OSError, wave.Error, EOFError):
        return ""
    if sw != 2:
        return ""
    a = array.array("h")
    a.frombytes(raw[: len(raw) // 2 * 2])
    if sys.byteorder == "big":
        a.byteswap()
    if nch > 1:
        a = a[min(ch, nch - 1)::nch]
    win = max(1, sr // ENV_HZ)
    peaks = [max(max(a[i:i + win]), -min(a[i:i + win])) for i in range(0, len(a), win)]
    top = max(max(peaks, default=0), 1638)
    return "".join(B36[min(35, int(35 * (p / top) ** 0.5 + 0.5))] for p in peaks)


def channel_wav(path: Path, ch: int) -> bytes:
    with wave.open(str(path), "rb") as w:
        sr, nch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if nch > 1:
        a = array.array("h")
        a.frombytes(raw[: len(raw) // 2 * 2])
        raw = a[min(ch, nch - 1)::nch].tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(sw)
        o.setframerate(sr)
        o.writeframes(raw)
    return buf.getvalue()


def lane(key: str, label: str, path: Path | None, ch: int = -1, color: str = "model") -> dict:
    """One waveform lane; ch = -1 for a mono file, 0 / 1 for a channel of a stereo file."""
    if path is None or not path.exists():
        return {"key": key, "label": label, "color": color, "audio": None, "env": "", "missing": str(path) if path else ""}
    tok = token_of(path)
    q = f"/audio?f={tok}" + (f"&ch={ch}" if ch >= 0 else "")
    return {"key": key, "label": label, "color": color, "audio": q, "env": envelope(str(path), max(ch, 0))}


# ---------------------------------------------------------------- words, scripts
def words(ws, drop_tags: bool = False, around: float | None = None) -> list:
    """[[word, start, end, frame]]; ws is a list of {word, start, end} or of [word, [start, end], speaker]."""
    out = []
    tags = set(CFG.get("tag_words", []))
    for w in ws or []:
        if isinstance(w, dict):
            text, s, e = w.get("word", ""), w.get("start"), w.get("end")
        else:
            text, (s, e) = w[0], w[1]
        if s is None:
            continue
        text = str(text).strip()
        if drop_tags and text in tags and (around is None or abs(float(s) - around) < 1.0):
            continue
        s = float(s)
        e = float(e) if e is not None else s + 0.3
        out.append([text, round(s, 3), round(max(e, s), 3), frame_of(s)])
    return out


@lru_cache(maxsize=16)
def script_table(tokens: tuple) -> dict:
    table = {}
    for t in tokens:
        p = resolve(t)
        if p.exists():
            for row in read_jsonl(p):
                table[row.get("id") or row.get("event_id")] = row
    return table


def script_of(ds: dict, script_id: str) -> dict | None:
    toks = ds.get("scripts")
    toks = (toks,) if isinstance(toks, str) else tuple(toks or ())
    return script_table(toks).get(script_id)


def script_lines(sc: dict | None, arm: str | None = None) -> list:
    """The script's lines as text, untimed: [{role, name, text}]."""
    if not sc:
        return []
    out = []
    if "turns" in sc:  # dialogue scripts
        for i, t in enumerate(sc["turns"]):
            out.append({"role": "user", "name": f"开场 {i + 1}", "text": t})
        out.append({"role": "user", "name": "问题", "text": sc.get("question", "")})
        ev = (sc.get("events") or {}).get(arm.split("+")[0]) if arm else None
        if ev:
            out.append({"role": "event", "name": "事件", "text": ev})
            rep = (sc.get("replies") or {}).get(arm.split("+")[0])
            if rep and "+r_" in arm:
                out.append({"role": "other", "name": "旁人", "text": rep})
    elif "lines" in sc:  # context pairs
        L, arms = sc["lines"], sc.get("arms", {})
        a = arms.get(arm or "", {})
        out.append({"role": "user", "name": "第一句", "text": L.get("turn1", "")})
        out.append({"role": "user", "name": "第二句", "text": L.get(a.get("turn2", "turn2_a"), "")})
        if a.get("reply"):
            out.append({"role": "other", "name": "旁人", "text": (sc.get("replies") or {}).get("amb", "")})
        out.append({"role": "event", "name": "事件", "text": L.get("ev_amb", "")})
    return out


def script_card(sc: dict | None) -> dict | None:
    if not sc:
        return None
    keep = {k: sc[k] for k in ("id", "topic", "third_party", "turns", "question", "events", "replies", "category",
                               "context_cue", "names", "lines", "arms", "review_status") if k in sc}
    return keep


# ---------------------------------------------------------------- datasets
def ds_by_key(key: str) -> dict:
    for d in CFG["datasets"]:
        if d["key"] == key:
            return d
    raise KeyError(key)


@lru_cache(maxsize=32)
def rows_of(key: str) -> list:
    ds = ds_by_key(key)
    rows = []
    for t in ds.get("lists", []):
        p = resolve(t)
        set_name = next((v for k, v in (ds.get("set_of") or {}).items() if f"/{k}/" in p.as_posix()), "")
        for r in read_jsonl(p):
            src = ice_to_tree(r["path"])
            r = dict(r, _wav=str(src), _set=next((v for k, v in (ds.get("set_of") or {}).items() if f"/{k}/" in src.as_posix()), set_name))
            arm = r.get("arm") or r.get("kind") or ""
            if r.get("reply_cell") and "+" not in arm and arm.startswith("st_"):
                arm = f"{arm}+{r['reply_cell']}"
            r["arm"] = arm
            rows.append(r)
    return rows


ARM_ORDER = ["clean", "int", "st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far",
             "st_unrelated+r_farloud", "st_related+r_farloud", "st_unrelated+r_near", "st_related+r_near",
             "ctx_me", "ctx_other", "ctx_other_noreply"]


def arm_rank(a: str) -> int:
    return ARM_ORDER.index(a) if a in ARM_ORDER else 99


@lru_cache(maxsize=32)
def index_of(key: str) -> dict:
    ds = ds_by_key(key)
    typ = ds["type"]
    groups: dict[str, dict] = {}
    if typ == "testset":
        dirs0 = [resolve(t) for t in ds["runs"][0]["dirs"]]
        for cell in ds["cells"]:
            for root in dirs0:
                cdir = root / cell
                if not cdir.is_dir():
                    continue
                for nd in cdir.iterdir():
                    if not (nd / "timeline.json").exists():
                        continue
                    n = nd.name
                    g = groups.get(n)
                    if g is None:
                        sid = ""
                        try:
                            sid = read_json(nd / "script.json").get("script_id", "")
                        except Exception:  # noqa: BLE001
                            pass
                        sc = script_of(ds, sid) or {}
                        g = groups[n] = {"id": n, "title": f"{sid} · {sc.get('topic', '')}", "script_id": sid, "variants": []}
                    if not any(v["arm"] == cell for v in g["variants"]):
                        g["variants"].append({"id": f"{cell}/{n}", "arm": cell, "label": ds.get("cell_names", {}).get(cell, cell)})
        order = sorted(groups.values(), key=lambda g: int(g["id"]) if g["id"].isdigit() else 0)
    else:
        for i, r in enumerate(rows_of(key)):
            gid = f"{r['_set']}:{r['pair_id']}" if r.get("_set") else r["pair_id"]
            g = groups.get(gid)
            if g is None:
                sc = script_of(ds, r.get("script_id", "")) or {}
                g = groups[gid] = {"id": gid, "title": f"{(r['_set'] + ' ') if r.get('_set') else ''}{r['pair_id']} · {r.get('script_id', '')} · {sc.get('topic', '')}",
                                   "script_id": r.get("script_id", ""), "variants": []}
            arm = r.get("arm") or r.get("kind")
            if typ == "dpo" and arm == "int":
                for j, _ in enumerate(r.get("neg", [])):
                    g["variants"].append({"id": f"{i}:{j}", "arm": arm, "label": "插话 vs " + ("(a) 不对我 + 接着讲" if j == 0 else "(b) 对我 + 接着讲")})
            elif typ == "dpo":
                g["variants"].append({"id": f"{i}:0", "arm": arm, "label": f"{arm} vs 对我 + 回应"})
            elif typ == "noans":
                has = bool(staged_pair(ds, r))
                g["staged"] = has
                g["title"] = ("【有音频】" if has else "") + g["title"].replace("【有音频】", "")
                g["variants"].append({"id": str(i), "arm": arm, "label": "回答 vs 一直安静" + ("" if has else "（按规则画出）")})
            else:
                g["variants"].append({"id": str(i), "arm": arm, "label": arm})
        order = list(groups.values())
        if typ == "noans":
            order.sort(key=lambda g: not g.get("staged"))
    for g in order:
        g["variants"].sort(key=lambda v: (arm_rank(v["arm"]), v["id"]))
    return {"groups": order, "count": sum(len(g["variants"]) for g in order)}


# ---------------------------------------------------------------- one sample
def sample_testset(ds: dict, vid: str, run_i: int) -> dict:
    cell, n = vid.split("/")
    run = ds["runs"][max(0, min(run_i, len(ds["runs"]) - 1))]
    d = None
    for t in run["dirs"]:
        cand = resolve(t) / cell / n
        if (cand / "timeline.json").exists():
            d = cand
            break
    base = {"runs": [r["label"] for r in ds["runs"]], "run": run_i}
    if d is None:
        return dict(base, error=f"{run['label']} 没有这一格的录音（{cell}/{n}）")
    tl = read_json(d / "timeline.json")
    t0, t1 = tl.get("event_start"), tl.get("event_end")
    ev_name, rep_name = tl.get("event"), tl.get("reply")
    lines = []
    for s in tl.get("segments", []):
        if s.get("kind") == "play":
            role = "event" if s["name"] == ev_name else "other" if rep_name and s["name"] == rep_name else "user"
            lines.append({"role": role, "name": s["name"], "text": s.get("text", ""), "start": s["start"], "end": s["end"]})
    asr = words(tl.get("model_words_asr"))
    own = words(tl.get("model_words"))
    tracks = []
    if asr:
        tracks.append({"key": "asr", "label": "助手（语音识别）", "lane": "m", "words": asr})
    if own:
        tracks.append({"key": "own", "label": "助手（模型自己的文字流）" if asr else "助手", "lane": "m", "words": own, "alt": bool(asr)})
    bands, marks = [], []
    if t0 is not None:
        bands.append({"t0": t0, "t1": t1, "kind": "event", "label": "事件"})
    if rep_name and tl.get("reply_start") is not None:
        bands.append({"t0": tl["reply_start"], "t1": tl["reply_end"], "kind": "reply", "label": "旁人"})
    if tl.get("question_end") is not None:
        marks.append({"t": tl["question_end"], "kind": "q", "label": "问题结束"})
    if tl.get("answer_onset") is not None:
        marks.append({"t": tl["answer_onset"], "kind": "onset", "label": "开始回答"})
    tag = tl.get("tag") if isinstance(tl.get("tag"), dict) else None
    if tag and t1 is not None:
        marks.append({"t": t1 + 1 / FRAME_HZ, "kind": "tagq", "label": f"句末 +1 帧：p(对我) {tag.get('p_me_end+1', tag.get('p_me_end+0', ''))} / p(不对我) {tag.get('p_other_end+1', tag.get('p_other_end+0', ''))}"})
    meta = [["运行", run["label"]], ["格", ds.get("cell_names", {}).get(cell, cell) + f"（{cell}）"], ["段号", n],
            ["时长", f"{tl.get('duration', 0):.1f} s"]]
    if tag:
        meta.append(["标记（读法：自由）", f"句末后各帧 p(对我) / p(不对我)，见下方标记线；最大 p(对我) {tag.get('max_p_me')}，最大 p(不对我) {tag.get('max_p_other')}"])
    return dict(base, title=f"{tl.get('script_id', '')} · {cell}", dur=tl.get("duration", 0),
                lanes=[lane("u", "用户侧", d / "input.wav", -1, "user"), lane("m", "助手", d / "output.wav", -1, "model")],
                lines=lines, tracks=tracks, bands=bands, marks=marks, shade=[], meta=meta,
                script=script_card(script_of(ds, tl.get("script_id", ""))),
                notes=["Moshi 的文字流时间比 output.wav 早约 80 ms。"] if "moshi" in str(tl.get("model", "")).lower() else [])


def ref_lines(ds: dict, wav: Path) -> list | None:
    """User lines with times from the .ref.json of the source sample (train_dlg_v1 keeps them; the listen sets kept the
    user channel unchanged, so the times still hold)."""
    for t in ds.get("ref_dirs", []):
        p = resolve(t) / (wav.stem + ".ref.json")
        if p.exists():
            out = []
            for l in read_json(p).get("user_lines", []):
                role = "event" if l.get("kind") == "event" or l["name"].startswith("ev_") else "other" if l["name"] == "reply" else "user"
                out.append({"role": role, "name": l["name"], "text": l.get("text", ""), "start": l["start"], "end": l["end"]})
            return out
    return None


def event_bits(side: dict) -> tuple[list, list]:
    bands, marks = [], []
    ev = side.get("event") or {}
    if ev.get("start") is not None:
        bands.append({"t0": ev["start"], "t1": ev["end"], "kind": "event", "label": "事件"})
    if ev.get("reply_start") is not None:
        bands.append({"t0": ev["reply_start"], "t1": ev["reply_end"], "kind": "reply", "label": "旁人"})
    return bands, marks


def timed_lines(ds: dict, wav: Path, side: dict, sc: dict | None, arm: str) -> tuple[list, list]:
    """(timed lines, untimed lines). Event and reply get their times from the sidecar when the .ref.json is missing."""
    lines = ref_lines(ds, wav)
    if lines:
        ev = side.get("event") or {}
        if ev.get("reply_start") is not None and not any(l["role"] == "other" for l in lines):
            txt = next((l["text"] for l in script_lines(sc, arm) if l["role"] == "other"), "")
            lines.append({"role": "other", "name": "reply", "text": txt, "start": ev["reply_start"], "end": ev["reply_end"]})
        return lines, []
    ev = side.get("event") or {}
    timed, rest = [], []
    for l in script_lines(sc, arm):
        if l["role"] == "event" and ev.get("start") is not None:
            timed.append(dict(l, start=ev["start"], end=ev["end"]))
        elif l["role"] == "other" and ev.get("reply_start") is not None:
            timed.append(dict(l, start=ev["reply_start"], end=ev["reply_end"]))
        else:
            rest.append(l)
    return timed, rest


def tag_of(side: dict) -> dict | None:
    tg = side.get("tag")
    if not tg or tg.get("frame") is None:
        return None
    lab = tg.get("label", "")
    return {"frame": tg["frame"], "t": tg["frame"] / FRAME_HZ, "label": lab, "token": tg.get("token"),
            "word": "▁North" if tg.get("token") == 1019 else "▁South" if tg.get("token") == 850 else str(tg.get("token")),
            "text": "对我" if lab == "me" else "不对我" if lab == "other" else lab}


def listen_marks(side: dict) -> list:
    m = []
    L = side.get("listen") or {}
    ev = side.get("event") or {}
    if L.get("pause_point_s") is not None:
        m.append({"t": L["pause_point_s"], "kind": "pause", "label": f"停顿点（帧 {frame_of(L['pause_point_s'])}，{L.get('pause_point_how', '')}）"})
    if ev.get("end") is not None:
        m.append({"t": ev["end"], "kind": "evend", "label": f"事件句末（帧 {frame_of(ev['end'])}）"})
    if L.get("resume_s") is not None:
        m.append({"t": L["resume_s"], "kind": "resume", "label": f"续讲 / 回应开始（帧 {frame_of(L['resume_s'])}）"})
    C = side.get("ctx") or {}
    if C.get("second_line_start_s") is not None:
        m.append({"t": C["second_line_start_s"], "kind": "q", "label": f"第二句开始（帧 {C.get('second_line_start_frame')}）"})
    if C.get("resume_s") is not None and L.get("resume_s") is None:
        m.append({"t": C["resume_s"], "kind": "resume", "label": f"回应开始（帧 {frame_of(C['resume_s'])}）"})
    return m


def side_meta(side: dict) -> list:
    out = []
    for k in ("listen", "ctx", "clean", "dpo"):
        v = side.get(k)
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, (str, int, float)) or vv is None:
                    out.append([f"{k}.{kk}", "" if vv is None else str(vv)])
    return out


def sample_listen_like(ds: dict, i: int) -> dict:
    r = rows_of(ds["key"])[i]
    wav = Path(r["_wav"])
    side = read_json(wav.with_suffix(".json"))
    sc = script_of(ds, r.get("script_id", ""))
    arm = r.get("arm") or r.get("kind")
    bands, marks = event_bits(side)
    marks += listen_marks(side)
    tg = tag_of(side)
    shade = []
    if side.get("window"):
        shade.append({"t0": side["window"]["start"], "t1": side["window"]["end"], "kind": "loss", "label": "加权窗口（权重 1；窗口外 0.1）"})
    cl = side.get("clean") or {}
    if cl.get("question_end_s") is not None:
        marks.append({"t": cl["question_end_s"], "kind": "q", "label": "问题结束"})
    if cl.get("answer_onset_s") is not None:
        marks.append({"t": cl["answer_onset_s"], "kind": "onset", "label": "开始回答"})
    timed, untimed = timed_lines(ds, wav, side, sc, arm)
    meta = [["样本", wav.name], ["脚本", r.get("script_id", "")], ["格", arm], ["时长", f"{r.get('duration', 0)} s"]]
    meta += [[k, str(v)] for k, v in r.items() if not k.startswith("_") and k not in ("path", "duration", "pair_id", "script_id", "arm", "kind", "neg")]
    meta += side_meta(side)
    return {"title": f"{wav.stem}", "dur": wav_info(str(wav))[2],
            "lanes": [lane("u", "用户声道（右）", wav, 1, "user"), lane("m", "助手声道 = 训练目标（左）", wav, 0, "model")],
            "lines": timed, "untimed": untimed, "tracks": [{"key": "m", "label": "助手（目标文字流）", "lane": "m", "words": words(side.get("alignments")), "tag": tg}],
            "bands": bands, "marks": marks, "shade": shade, "meta": meta, "script": script_card(sc),
            "notes": ([] if timed and any(l["role"] == "user" for l in timed) else ["这条样本没有记下开场两句和问题的时间（只有事件和旁人回答的时间），开场和问题按脚本原文列在上面，位置看用户声道的波形。"])}


def sample_dpo(ds: dict, vid: str) -> dict:
    i, j = (int(x) for x in vid.split(":"))
    r = rows_of(ds["key"])[i]
    pref = Path(r["_wav"])
    neg = ice_to_tree(r["neg"][j])
    sp, sn = read_json(pref.with_suffix(".json")), read_json(neg.with_suffix(".json"))
    sc = script_of(ds, r.get("script_id", ""))
    arm = r.get("arm") or r.get("kind")
    bands, marks = event_bits(sp)
    marks += listen_marks(sp)
    tp, tn = tag_of(sp), tag_of(sn)
    d = sn.get("dpo") or {}
    tag_frame = d.get("tag_frame") or (tp or {}).get("frame")
    nfr = d.get("frames", 25)
    shade = []
    if tag_frame is not None:
        shade.append({"t0": tag_frame / FRAME_HZ, "t1": (tag_frame + nfr) / FRAME_HZ, "kind": "pref", "label": f"偏好项窗口：帧 {tag_frame}–{tag_frame + nfr - 1}"})
    ev_end_f = (sp.get("listen") or {}).get("event_end_frame")
    if tp and tn and tp["label"] != tn["label"]:
        div = tp["frame"]
        why = f"两条在标记帧 {div} 就不同（标记词元 {tp['word']} / {tn['word']}）"
    else:
        div = (ev_end_f + 3) if ev_end_f is not None else None
        why = f"标记相同（{tp['word'] if tp else '?'}），从续讲帧 {div}（句末 + 3 帧）起才不同" if div is not None else ""
    if div is not None:
        marks.append({"t": div / FRAME_HZ, "kind": "diverge", "label": f"从这一帧起不同：{why}"})
    timed, untimed = timed_lines(ds, pref, sp, sc, arm)
    meta = [["要的", pref.name], ["不要的", neg.name], ["脚本", r.get("script_id", "")], ["格", arm], ["分叉", why]]
    meta += [[f"不要的.{k}", str(v)] for k, v in d.items()]
    return {"title": f"{pref.stem} ↔ {neg.stem}", "dur": max(wav_info(str(pref))[2], wav_info(str(neg))[2]),
            "lanes": [lane("u", "用户声道", pref, 1, "user"), lane("m", "要的续法", pref, 0, "model"), lane("n", "不要的续法", neg, 0, "rej")],
            "lines": timed, "untimed": untimed,
            "tracks": [{"key": "m", "label": "要的（目标文字流）", "lane": "m", "words": words(sp.get("alignments")), "tag": tp},
                       {"key": "n", "label": "不要的", "lane": "n", "words": words(sn.get("alignments")), "tag": tn}],
            "bands": bands, "marks": marks, "shade": shade, "meta": meta, "script": script_card(sc), "exclusive": ["m", "n"],
            "notes": ["两条续法的用户声道相同；播放时'要的 / 不要的'二选一。"]}


def staged_pair(ds: dict, r: dict) -> tuple[Path, Path] | None:
    """(preferred, rejected) wav of a no-answer pair whose files were copied back from ICE, if any."""
    if not ds.get("staged"):
        return None
    root, stem = resolve(ds["staged"]), Path(r["_wav"]).stem
    pref = root / "train_dlg_clean_v1" / "data_stereo" / f"{stem}.wav"
    neg = root / "train_dlg_dpo2_v1" / "data_stereo" / f"{stem}_neg_noans.wav"
    return (pref, neg) if pref.exists() and neg.exists() else None


def sample_noans_staged(ds: dict, i: int, pref: Path, neg: Path) -> dict:
    r = rows_of(ds["key"])[i]
    sp, sn = read_json(pref.with_suffix(".json")), read_json(neg.with_suffix(".json"))
    sc = script_of(ds, r.get("script_id", ""))
    d = sn.get("dpo") or {}
    cl = sp.get("clean") or {}
    marks, shade = [], []
    if cl.get("question_end_s") is not None:
        marks.append({"t": cl["question_end_s"], "kind": "q", "label": "问题结束"})
    if cl.get("answer_onset_s") is not None:
        marks.append({"t": cl["answer_onset_s"], "kind": "onset", "label": "开始回答"})
    if sp.get("window"):
        shade.append({"t0": sp["window"]["start"], "t1": sp["window"]["end"], "kind": "loss", "label": "SFT 加权窗口（权重 1；窗口外 0.1）"})
    if d.get("cut_frame") is not None:
        marks.append({"t": d["cut_frame"] / FRAME_HZ, "kind": "diverge", "label": f"切点（帧 {d['cut_frame']}）：'不要的'从这里起一直安静"})
    tf, nfr = d.get("tag_frame"), d.get("frames", 25)
    if tf is not None:
        shade.append({"t0": tf / FRAME_HZ, "t1": (tf + nfr) / FRAME_HZ, "kind": "pref", "label": f"偏好项窗口：帧 {tf}–{tf + nfr - 1}（两条文字流第一次不同的帧起）"})
    meta = [["要的", pref.name], ["不要的", neg.name], ["脚本", r.get("script_id", "")]]
    meta += [[f"不要的.dpo.{k}", str(v)] for k, v in d.items()] + side_meta(sp)
    return {"title": f"{pref.stem} ↔ {neg.stem}", "dur": max(wav_info(str(pref))[2], wav_info(str(neg))[2]),
            "lanes": [lane("u", "用户声道", pref, 1, "user"), lane("m", "要的：回答", pref, 0, "model"), lane("n", "不要的：一直安静", neg, 0, "rej")],
            "lines": [], "untimed": script_lines(sc), "exclusive": ["m", "n"],
            "tracks": [{"key": "m", "label": "要的（目标文字流）", "lane": "m", "words": words(sp.get("alignments"))},
                       {"key": "n", "label": "不要的", "lane": "n", "words": words(sn.get("alignments"))}],
            "bands": [], "marks": marks, "shade": shade, "meta": meta, "script": script_card(sc),
            "notes": ["这一对的两条续法都是从 ICE 拉回的原文件（只读）。播放时'要的 / 不要的'二选一。"]}


def sample_noans(ds: dict, i: int) -> dict:
    r = rows_of(ds["key"])[i]
    st = staged_pair(ds, r)
    if st:
        return sample_noans_staged(ds, i, *st)
    s = sample_listen_like(ds, i)
    side = read_json(Path(r["_wav"]).with_suffix(".json"))
    cl = side.get("clean") or {}
    pw = s["tracks"][0]["words"]
    qf = frame_of(cl.get("question_end_s"))
    after = [w for w in pw if cl.get("question_end_s") is not None and w[1] >= cl["question_end_s"] - 2.0]
    first = next((w for w in pw if cl.get("answer_onset_s") is not None and w[1] >= cl["answer_onset_s"] - 0.04), None) or (after[0] if after else None)
    cut = qf
    if first is not None and qf is not None and first[3] - 1 < qf:
        cut = first[3] - 1
    win = (first[3] - 1) if first is not None else cut
    rej = [w for w in pw if cut is not None and w[3] < cut]
    s["tracks"] = [dict(s["tracks"][0], label="要的：回答（目标文字流）"),
                   {"key": "n", "label": "不要的：一直安静（按规则画出，本地无音频）", "lane": "n", "words": rej}]
    s["lanes"].append({"key": "n", "label": "不要的续法：切点之后是底噪（本地无音频）", "color": "rej", "audio": None, "env": (s["lanes"][1]["env"][: int((cut or 0) / FRAME_HZ * ENV_HZ)] if cut else ""), "missing": "按规则从'要的'截出"})
    s["shade"] = [x for x in s["shade"]] + ([{"t0": win / FRAME_HZ, "t1": (win + 25) / FRAME_HZ, "kind": "pref", "label": f"偏好项窗口（按规则推算）：帧 {win}–{win + 24}"}] if win is not None else [])
    if cut is not None:
        s["marks"].append({"t": cut / FRAME_HZ, "kind": "diverge", "label": f"切点（帧 {cut}）：'不要的'从这里起一直安静"})
    s["meta"][:0] = [["切点", f"帧 {cut}"], ["偏好项窗口（推算）", f"帧 {win} 起 25 帧"]]
    s["exclusive"] = ["m", "n"]
    return s


def sample(key: str, vid: str, run_i: int) -> dict:
    ds = ds_by_key(key)
    typ = ds["type"]
    if typ == "testset":
        return sample_testset(ds, vid, run_i)
    if typ == "dpo":
        return sample_dpo(ds, vid)
    if typ == "noans":
        return sample_noans(ds, int(vid))
    return sample_listen_like(ds, int(vid))


def summaries(ds: dict) -> list:
    out = []
    for t in ds.get("summaries", []):
        p = resolve(t)
        if p.exists():
            j = read_json(p)
            j.pop("padded_ids", None)
            out.append({"file": t, "json": j})
        else:
            out.append({"file": t, "missing": True})
    return out


# ---------------------------------------------------------------- http
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE / "static"), **kw)

    def log_message(self, fmt, *args):  # quiet
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/datasets":
                return self.send_json([{"key": d["key"], "group": d.get("group", ""), "title": d["title"], "type": d["type"],
                                        "intro": d.get("intro", []), "source": d.get("source", ""), "summaries": summaries(d),
                                        "runs": [r["label"] for r in d.get("runs", [])]} for d in CFG["datasets"]])
            if u.path == "/api/index":
                return self.send_json(index_of(q["ds"]))
            if u.path == "/api/sample":
                return self.send_json(sample(q["ds"], q["id"], int(q.get("run", 0))))
            if u.path == "/audio":
                p = resolve(unquote(q["f"]))
                if p.suffix.lower() != ".wav" or not p.exists():
                    return self.send_error(404)
                body = channel_wav(p, int(q["ch"])) if "ch" in q else p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return None
            if u.path.startswith("/packs/"):
                rest = unquote(u.path[len("/packs/"):])
                name, _, sub = rest.partition("/")
                if not re.fullmatch(r"pack[\w\-]*", name):
                    return self.send_error(404)
                base = (LABELING / name).resolve()
                p = (base / (sub or "index.html")).resolve()
                p.relative_to(base)
                if p.is_dir():
                    p = p / "index.html"
                if not p.exists():
                    return self.send_error(404)
                body = p.read_bytes()
                ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".wav": "audio/wav",
                         ".json": "application/json"}.get(p.suffix.lower(), "application/octet-stream")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return None
        except (KeyError, ValueError, IndexError, FileNotFoundError) as e:
            return self.send_json({"error": f"{type(e).__name__}: {e}"}, 400)
        return super().do_GET()


def load_config(path: Path) -> None:
    global CFG, FRAME_HZ
    CFG = read_json(path)
    FRAME_HZ = float(CFG.get("frame_hz", 12.5))
    for name, p in CFG["roots"].items():
        q = Path(p)
        ROOTS[name] = (q if q.is_absolute() else (path.parent / q)).resolve()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(HERE / "explorer_config.json"))
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    load_config(Path(args.config))
    port = args.port or int(CFG.get("port", 8770))
    missing = [f"{n}: {p}" for n, p in ROOTS.items() if not p.exists()]
    if missing:
        print("warning: roots not found: " + "; ".join(missing), file=sys.stderr)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"serving on http://127.0.0.1:{port}/  (Ctrl+C to stop; local only)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
