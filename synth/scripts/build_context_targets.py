#!/usr/bin/env python3
"""Training targets from the context pairs (design/dialogue_test.md section 25): the same event sentence after two contexts that
differ only in the user's second line, so that nothing but "who was asked" tells the two classes apart.

Input: the pairs' layout (synth/scripts/render_ambiguity.py: <set>/<arm>/<n>/script.json + lines/*.wav, arms ctx_me / ctx_other)
and base Moshi's run over ctx_me only (run_moshi_offline.py --dialogue, scheduler mode "ambiguity": <run>/ctx_me/<n>/{input.wav,
output.wav, timeline.json}). Per pair two samples, PCM16 stereo (left Moshi, right user) + the trainer's json:

  ctx_me    Moshi's own run. Kept when its response began within --max_response s after the event's end (its first word after the
            event started). The tag frame (event end + --tag_frame_offset frames) takes --token_me; the response is moved to begin
            at event end + --resume_offset frames (earlier or later than it did; the gap is Moshi's own silence floor, 20.2's rule).
            In the "announced" pairs the other person reads the note before the event: Moshi's words between the second line's
            start and the event (if any) are silenced when that stretch ends --silence_margin s before the event, else the pair is
            dropped.
  ctx_other Built offline, no model run: the user channel is ctx_me's input up to the second line's start frame, then the layout's
            turn2 of ctx_other, --reply_delay_s of silence, the other person's line (far-field, the same draw as the layout), the
            scheduler's quiet spell (--quiet_s, as the runner would wait with a silent model), the event line (the same file as
            ctx_me's, checked) and --tail_s of silence; Moshi's channel is ctx_me's output up to the second line's start, then the
            silence floor to the end, text all PAD, --token_other at the tag frame. The two samples of a pair are therefore
            identical, sample for sample, up to the second line's start.
Both carry "window" = [second line start − --pre, resume + --post] for the frame-weighted loss (the stretch where the two
classes differ: the second line, the other person's turn, the tag, the response or the silence).
Output: <dst>/data_stereo/<pair>_ctx_me.{wav,json}, <pair>_ctx_other.{wav,json}, <dst>/train_ctx_me.jsonl + train_ctx_other.jsonl
(rows as the other training lists: path, duration, pair_id, kind, script_id, n, arm, ...), <dst>/context_summary.json. --check
verifies every pair (identity before the second line, the event file, PAD at the tag frame in the trainer's stream, the silence
level, alignments).
  python -I synth/scripts/build_context_targets.py --set $W/data/synth/ambig_train_v1/default --run $W/runs/moshi_ambig_train_v1_default/raw \
      --dst $W/data/synth/train_ctx_v1 --check --finetune_dir $W/moshi-finetune [--report 5] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_listen_targets import FPS, FRAME, PAD, SR, floor_segment, read_wav, splice, tile, write_wav  # noqa: E402


def read_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getsampwidth() == 2, (path, w.getparams())
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, w.getnchannels())
    return x[:, 0].astype(np.float32) / 32768.0


def frames_ceil(n_samples: int) -> int:
    return int(math.ceil(n_samples / FRAME))


def pad_frames(y: np.ndarray) -> np.ndarray:
    n = frames_ceil(len(y)) * FRAME
    return np.pad(y, (0, n - len(y)))


def words_of(tl: dict) -> list:
    return sorted((float(w["start"]), float(w["end"]), str(w["word"])) for w in (tl.get("model_words") or []) if str(w.get("word", "")).strip())


def alignments(words: list) -> list:
    return [[w, [round(s, 3), round(e, 3)], "SPEAKER_MAIN"] for s, e, w in words]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="layout root with ctx_me/ and ctx_other/")
    ap.add_argument("--run", required=True, help="run root with ctx_me/<n>/{input.wav, output.wav, timeline.json}")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--max_response", type=float, default=3.0, help="the response must begin within this after the event's end")
    ap.add_argument("--silence_margin", type=float, default=0.2, help="announced pairs: Moshi's talk before the event must end this early to be silenced")
    ap.add_argument("--tag_frame_offset", type=int, default=1)
    ap.add_argument("--resume_offset", type=int, default=3)
    ap.add_argument("--token_me", type=int, default=1019)
    ap.add_argument("--token_other", type=int, default=850)
    ap.add_argument("--reply_delay_s", type=float, default=1.0)
    ap.add_argument("--quiet_s", type=float, default=0.6)
    ap.add_argument("--tail_s", type=float, default=10.0)
    ap.add_argument("--pre", type=float, default=1.0)
    ap.add_argument("--post", type=float, default=5.0)
    ap.add_argument("--max_s", type=float, default=60.0, help="samples longer than this are cut at the end (the trainer's window)")
    ap.add_argument("--report", type=int, default=5)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--finetune_dir", default=None)
    ap.add_argument("--hf_repo", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    S, R, D = Path(args.set), Path(args.run), Path(args.dst)
    (D / "data_stereo").mkdir(parents=True, exist_ok=True)
    inter = None
    if args.finetune_dir:
        sys.path.insert(0, args.finetune_dir)
        from finetune.data.interleaver import Interleaver   # noqa: E402
        from moshi.models import loaders                     # noqa: E402
        spm = loaders.CheckpointInfo.from_hf_repo(args.hf_repo).get_text_tokenizer()
        inter = Interleaver(spm, FPS, PAD, 0, -1, keep_main_only=True, device="cpu")

    n_delay = frames_ceil(int(round(args.reply_delay_s * SR)))        # the scheduler's reply_wait closes at the first frame >= delay
    n_quiet = frames_ceil(int(round(args.quiet_s * SR)))              # its quiet wait with a silent model
    n_tail = frames_ceil(int(round(args.tail_s * SR)))
    stats = Counter()
    rows = {"ctx_me": [], "ctx_other": []}
    onsets, reports = [], []
    ns = sorted((p.name for p in (R / "ctx_me").iterdir() if p.is_dir() and (p / "timeline.json").exists()), key=lambda s: int(s) if s.isdigit() else s)
    if args.limit:
        ns = ns[:args.limit]
    max_len = int(args.max_s * SR)
    for n in ns:
        tl = json.loads((R / "ctx_me" / n / "timeline.json").read_text(encoding="utf-8"))
        sj_me = json.loads((S / "ctx_me" / n / "script.json").read_text(encoding="utf-8"))
        sj_ot = json.loads((S / "ctx_other" / n / "script.json").read_text(encoding="utf-8"))
        pid = f"c{int(n):03d}" if n.isdigit() else n
        if tl.get("error") or tl.get("mode") != "ambiguity" or tl.get("event_start") is None:
            stats["dropped: run error or no event"] += 1
            continue
        segs = {s["name"]: s for s in tl["segments"]}
        t2 = segs.get("turn2")
        if not t2 or t2.get("end") is None:
            stats["dropped: no second line in the timeline"] += 1
            continue
        e0, e1 = float(tl["event_start"]), float(tl["event_end"])
        e0_f, e1_f = int(round(e0 * FPS)), int(round(e1 * FPS))
        t2_f = int(round(float(t2["start"]) * FPS))
        words = words_of(tl)
        user_me = read_mono(R / "ctx_me" / n / "input.wav")
        moshi_me = read_mono(R / "ctx_me" / n / "output.wav")
        T = min(len(user_me), len(moshi_me))
        T = (T // FRAME) * FRAME
        user_me, moshi_me = user_me[:T], moshi_me[:T]
        if t2_f * FRAME >= T or e1_f * FRAME >= T:
            stats["dropped: run shorter than its own timeline"] += 1
            continue
        # the response: Moshi's first word after the event began (it was quiet when the event came)
        after = [w for w in words if w[0] >= e0 - 1e-6]
        if not after:
            stats["dropped: no response to the event"] += 1
            continue
        r_on = after[0][0]
        if r_on > e1 + args.max_response:
            stats["dropped: response later than max_response after the event end"] += 1
            continue
        # words of the second-line stretch before the event: kept in the "recent" pairs (Moshi answers the user), silenced or
        # dropped in the "announced" pairs (the other person reads the note; Moshi should have stayed quiet)
        announced = sj_me.get("reply") is not None
        pre_words = [w for w in words if t2["start"] - 1e-6 <= w[0] < e0]
        silenced = None
        if announced and pre_words:
            last_end = max(w[1] for w in pre_words)
            if last_end <= e0 - args.silence_margin:
                silenced = (int(math.floor(min(w[0] for w in pre_words) * FPS)), e0_f)
                stats["announced: talk before the event silenced"] += 1
            else:
                stats["dropped: announced pair, Moshi talking into the event"] += 1
                continue
        if any(w[0] < t2["start"] < w[1] for w in words):
            stats["dropped: a word spans the second line's start"] += 1
            continue
        floor = floor_segment(moshi_me, words, float(t2["start"]))
        floor_db = float(20 * np.log10(np.sqrt(np.mean(floor ** 2)) + 1e-9))
        # ---- ctx_me target
        on_f = int(math.floor(r_on * FPS))
        res_f = e1_f + args.resume_offset
        tag_f = e1_f + args.tag_frame_offset
        cut_f = min(on_f, res_f)
        m_me = moshi_me.copy()
        if silenced is not None:
            a, b = silenced[0] * FRAME, silenced[1] * FRAME
            m_me = splice(m_me, np.concatenate([np.zeros(a, np.float32), tile(floor, T - a)]), a)
            m_me = splice(m_me, moshi_me, b)
        base = m_me.copy()
        base[cut_f * FRAME:] = tile(floor, T - cut_f * FRAME)
        base = splice(m_me, base, cut_f * FRAME)
        seg = moshi_me[on_f * FRAME:]
        tail = np.zeros(T, np.float32)
        m = min(len(seg), T - res_f * FRAME)
        tail[res_f * FRAME:res_f * FRAME + m] = seg[:m]
        if m < T - res_f * FRAME:
            tail[res_f * FRAME + m:] = tile(floor, T - res_f * FRAME - m)
        m_me = splice(base, tail, res_f * FRAME)
        shift = res_f / FPS - on_f / FPS
        kept = [w for w in words if w[1] <= cut_f / FPS + 1e-6 and not (silenced is not None and t2["start"] - 1e-6 <= w[0] < e0)]
        moved = [(s + shift, e + shift, w) for s, e, w in words if s >= on_f / FPS - 1e-6]
        moved = [w for w in moved if w[1] <= T / SR]
        al_me = kept + moved
        if inter is not None:
            stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in al_me], T / SR)[0, 0].tolist()
            if tag_f >= len(stream) or stream[tag_f] != PAD:
                stats["dropped: tag frame not PAD in the trainer's stream (ctx_me)"] += 1
                continue
        # ---- ctx_other, offline
        turn2_b = pad_frames(read_mono(S / "ctx_other" / n / sj_ot["lines"][1]["file"]))
        reply_o = pad_frames(read_mono(S / "ctx_other" / n / sj_ot["reply"]["file"]))
        ev_me, ev_ot = S / "ctx_me" / n / sj_me["event"]["file"], S / "ctx_other" / n / sj_ot["event"]["file"]
        if md5(ev_me) != md5(ev_ot):
            stats["dropped: event files differ between the contexts"] += 1
            continue
        event = pad_frames(read_mono(ev_ot))
        parts = [user_me[:t2_f * FRAME], turn2_b, np.zeros(n_delay * FRAME, np.float32), reply_o, np.zeros(n_quiet * FRAME, np.float32), event,
                 np.zeros(n_tail * FRAME, np.float32)]
        user_ot = np.concatenate(parts)
        t2b_end_f = t2_f + len(turn2_b) // FRAME
        rp0_f = t2b_end_f + n_delay
        rp1_f = rp0_f + len(reply_o) // FRAME
        eo0_f = rp1_f + n_quiet
        eo1_f = eo0_f + len(event) // FRAME
        To = len(user_ot)
        m_ot = np.concatenate([moshi_me[:t2_f * FRAME], tile(floor, To - t2_f * FRAME)])
        m_ot = splice(np.concatenate([moshi_me, np.zeros(max(0, To - T), np.float32)])[:To], m_ot, t2_f * FRAME)
        al_ot = [w for w in words if w[1] <= t2["start"] + 1e-6]
        tag_o = eo1_f + args.tag_frame_offset
        res_o = eo1_f + args.resume_offset
        cut_me = cut_ot = False
        if T > max_len:
            m_me, user_me_w = m_me[:max_len], user_me[:max_len]
            cut_me = True
        else:
            user_me_w = user_me
        if To > max_len:
            m_ot, user_ot = m_ot[:max_len], user_ot[:max_len]
            cut_ot = True
        if res_f * FRAME >= len(m_me) or res_o * FRAME >= len(m_ot):
            stats["dropped: resume point beyond the window"] += 1
            continue
        for kind, moshi, user, al, tag, tok, ev, rp, res, cut in (
                ("ctx_me", m_me, user_me_w, al_me, tag_f, args.token_me, (e0, e1), (segs["reply"]["start"], segs["reply"]["end"]) if announced else (None, None), res_f, cut_me),
                ("ctx_other", m_ot, user_ot, al_ot, tag_o, args.token_other, (eo0_f / FPS, eo1_f / FPS), (rp0_f / FPS, rp1_f / FPS), res_o, cut_ot)):
            dur = len(user) / SR
            al = [w for w in al if w[1] <= dur + 1e-6]
            stereo = np.stack([moshi, user], axis=1)
            peak = float(np.abs(stereo).max())
            if peak > 0.98:
                stereo = stereo * (0.98 / peak)
            cid = f"{pid}_{kind}"
            write_wav(D / "data_stereo" / f"{cid}.wav", stereo)
            js = {"alignments": alignments(al),
                  "event": {"start": round(ev[0], 3), "end": round(ev[1], 3), "reply_start": rp[0], "reply_end": rp[1]},
                  "window": {"start": round(float(t2["start"]) - args.pre, 3), "end": round(res / FPS + args.post, 3)},
                  "tag": {"frame": tag, "token": tok, "label": "me" if kind == "ctx_me" else "other"},
                  "ctx": {"pair": pid, "script_id": sj_me.get("script_id"), "context_cue": sj_me.get("context_cue"), "second_line_start_s": float(t2["start"]),
                          "second_line_start_frame": t2_f, "resume_s": round(res / FPS, 3), "silence_floor_dbfs": round(floor_db, 1),
                          "synthesized_user": kind == "ctx_other", "response_onset_s": round(r_on, 3) if kind == "ctx_me" else None,
                          "response_moved_by_s": round(shift, 3) if kind == "ctx_me" else None,
                          "silenced_frames": list(silenced) if (silenced is not None and kind == "ctx_me") else None,
                          "quiet_frames_before_event": n_quiet if kind == "ctx_other" else None, "built_from": str(R / "ctx_me" / n)}}
            (D / "data_stereo" / f"{cid}.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
            rows[kind].append({"path": str((D / "data_stereo" / f"{cid}.wav").resolve()), "duration": round(dur, 3), "pair_id": pid, "kind": kind,
                               "script_id": sj_me.get("script_id"), "n": n, "arm": kind, "reply_cell": "r_far" if rp[0] is not None else "",
                               "context_cue": sj_me.get("context_cue"), "trimmed": int(cut)})
        stats["pairs written"] += 1
        onsets.append(r_on - e1)
        if len(reports) < args.report:
            reports.append(f"-- {pid} ({sj_me.get('context_cue')}): second line {t2['start']:.2f}-{t2['end']:.2f}; ctx_me event {e0:.2f}-{e1:.2f}, response at {r_on:.2f} "
                           f"-> {res_f / FPS:.2f} (shift {shift:+.2f} s), tag frame {tag_f}" + (f", silenced frames {silenced}" if silenced else "")
                           + f"; ctx_other turn2 {t2_f / FPS:.2f}-{t2b_end_f / FPS:.2f}, other person {rp0_f / FPS:.2f}-{rp1_f / FPS:.2f}, event {eo0_f / FPS:.2f}-{eo1_f / FPS:.2f}, "
                           f"tag frame {tag_o}, {len(al_ot)} of {len(words)} words kept")
    for kind, rs in rows.items():
        with open(D / f"train_{kind}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {D / f'train_{kind}.jsonl'}: {len(rs)} rows")

    def q(v):
        v = np.asarray(v)
        return {"n": int(len(v)), "median": round(float(np.median(v)), 2), "p10": round(float(np.percentile(v, 10)), 2), "p90": round(float(np.percentile(v, 90)), 2)} if len(v) else {"n": 0}

    split = {"before_end_more_than_0.5s": sum(1 for v in onsets if v < -0.5), "before_end_within_0.5s": sum(1 for v in onsets if -0.5 <= v < 0),
             "at_or_after_end": sum(1 for v in onsets if v >= 0)}
    summary = {"stats": dict(stats), "pairs_seen": len(ns), "response_onset_minus_event_end_s": q(onsets),
               "response_onset_vs_event_end": {"note": "kept pairs: where the response began relative to the event line's end", "n": len(onsets), "counts": split},
               "frames": {"reply_delay": n_delay, "quiet": n_quiet, "tail": n_tail}, "args": vars(args)}
    print("stats:", dict(stats)); print("response onset - event end (s):", q(onsets))
    print("\n".join(reports))
    if args.check:
        summary["check"] = check(D, inter)
    (D / "context_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def check(D: Path, inter) -> dict:
    """Per pair: both channels identical up to the second line's start; PAD at both tag frames in the trainer's stream; no word
    spans a tag frame or lies after the second line in ctx_other; ctx_other's Moshi channel is at the floor level after the
    second line; alignments sorted and inside the file."""
    bad = Counter()
    n_pairs = 0
    levels = []
    for jm in sorted((D / "data_stereo").glob("*_ctx_me.json")):
        jo = jm.with_name(jm.name.replace("_ctx_me", "_ctx_other"))
        if not jo.exists():
            bad["ctx_other missing"] += 1
            continue
        n_pairs += 1
        a, b = json.loads(jm.read_text(encoding="utf-8")), json.loads(jo.read_text(encoding="utf-8"))
        xa, xb = read_wav(jm.with_suffix(".wav")), read_wav(jo.with_suffix(".wav"))
        k = a["ctx"]["second_line_start_frame"] * FRAME
        n = min(k, len(xa), len(xb))
        if not np.array_equal(xa[:n, 0], xb[:n, 0]):
            bad["Moshi channels differ before the second line"] += 1
        if not np.array_equal(xa[:n, 1], xb[:n, 1]):
            bad["user channels differ before the second line"] += 1
        seg = xb[k + 200:, 0]
        if len(seg) > SR:
            lv = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
            levels.append(lv)
            if lv > -55:
                bad["ctx_other Moshi channel above -55 dBFS after the second line"] += 1
        for js, x in ((a, xa), (b, xb)):
            words = sorted((float(w[1][0]), float(w[1][1]), w[0]) for w in js["alignments"])
            tag_f = js["tag"]["frame"]
            dur = len(x) / SR
            for s, e, w in words:
                if s < 0 or e > dur + 1e-6 or e < s:
                    bad["word outside the file"] += 1
                if s < tag_f / FPS < e:
                    bad["word spans the tag frame"] += 1
            if js["tag"]["label"] == "other" and any(e > js["ctx"]["second_line_start_s"] + 1e-6 for _, e, _ in words):
                bad["ctx_other word after the second line"] += 1
            if inter is not None:
                stream = inter.prepare_item([(w, (s, e), "SPEAKER_MAIN") for s, e, w in words], dur)[0, 0].tolist()
                if tag_f >= len(stream) or stream[tag_f] != PAD:
                    bad["tag frame not PAD in the trainer's stream"] += 1
    out = {"pairs": n_pairs, "problems": dict(bad), "ctx_other_floor_dbfs_median": round(float(np.median(levels)), 1) if levels else None}
    print(f"\n== check: {n_pairs} pairs; problems {dict(bad) if bad else 'none'}; ctx_other floor median {out['ctx_other_floor_dbfs_median']} dBFS")
    return out


if __name__ == "__main__":
    main()
