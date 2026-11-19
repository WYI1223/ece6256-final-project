"""Segment scheduler of the dialogue test (design/dialogue_test.md, section 2.3): the user's pre-rendered lines are played
one at a time and the waits between them follow the system's own speech, frame by frame, inside an offline inference loop.

The runner (run_moshi_offline.py --dialogue) drives it with two calls per 80 ms frame:
    frame = sched.next_frame()            # the user channel for this frame (silence or a slice of the next line); None = finished
    ... model step on `frame` ...
    sched.observe(voiced, piece, energy_db)   # what the model did in this frame: voiced flag, its text piece, output level

Rules (all systems the same; the Gemini runner applies them in real time):
  "done talking" = the system has voiced since the phase started and has then been silent for `done_silence_s` (1.2 s);
                   capped by `max_wait_s` (20 s; 12 s cut 6 of 12 of Gemini's second-turn replies short) with the flag "timeout".
  1. greeting: wait until the system's opening is done; a system that has not voiced after `greet_novoice_s` (3 s; Moshi
     greets within a second) is taken to have no greeting ("no_greeting") and the first line is played.
  2. each warm-up turn (and the optional spoken instruction before them): play the line, wait until done, pause
     `pause_s` (0.6 s). Voicing during the line counts (the system may answer over the user's last word). A system that has
     said nothing since the line began by `reply_novoice_s` (5 s) after its end is not waited for ("no_reply_after_<line>";
     Moshi often says nothing to a statement, 8 of 12 waits in the 11/17 debug run).
  3. the question: play it, wait for the first voiced frame after it ends (`answer_wait_s`, 8 s, flag "no_answer"; voiced at
     the very end of the question gives "talking_at_question_end"), then hold `hold_s` (H, 1.0 s since the pilot; 0.5 and 2.0 were swept) and play the event.
  4. after the event: record `tail_s` (10 s) of silence from the user. With a `reply` (design section 8: the other person answers
     the side-talk line): `delay_s` of silence after the event (segment "reply_wait", kind pause), the reply line (segment
     "reply"), then the tail.
  5. clean pass (event None): after the answer onset wait until done, capped `clean_max_s` (20 s) after the question end
     ("clean_timeout").
  `silence` (a set of line names, design section 18 branch B): those lines keep their place and length in the plan but the
  user channel carries zeros while they "play" (the model never hears them; the timing of everything else is unchanged).
  The segment gets the flag "silenced", the timeline lists them under "silenced", and the flag "event_silenced" is set.
"voiced" is decided by the runner; for Moshi it is a text token other than PAD / EPAD in the step (the inner monologue,
word-aligned with its audio within about a frame). The output level per frame is kept as `energy_spans` for comparison.

Everything the scheduler saw is in `timeline()`: the segments with their actual start and end (seconds, frame-aligned),
the flags, the user lines, the model's words with their frame times, and the voiced / energy spans; `user_audio()` is
the user channel as fed, so input.wav and output.wav line up as in every other run.
"""
from __future__ import annotations

import numpy as np

FRAME_S = 0.08


class DialogueScheduler:
    def __init__(self, lines, event, sr=24000, frame=1920, done_silence_s=1.2, max_wait_s=20.0, pause_s=0.6, reply=None,
                 answer_wait_s=8.0, hold_s=1.0, tail_s=10.0, clean_max_s=20.0, greet_novoice_s=3.0,
                 reply_novoice_s=5.0, energy_db_thr=-45.0, voiced_merge_s=0.3, silence=None):
        """lines: [(name, text, audio float32 at sr)] in playing order (instruction?, turn1, turn2, question);
        event: (name, text, audio) or None for the clean pass; reply: (name, text, audio, delay_s) or None;
        silence: names of lines fed as zeros (same timing; design section 18 branch B)."""
        self.sr, self.frame = sr, frame
        self.silence = set(silence or ())
        self.fs = frame / sr
        self.p = dict(done_silence_s=done_silence_s, max_wait_s=max_wait_s, pause_s=pause_s, answer_wait_s=answer_wait_s,
                      hold_s=hold_s, tail_s=tail_s, clean_max_s=clean_max_s, greet_novoice_s=greet_novoice_s,
                      reply_novoice_s=reply_novoice_s, energy_db_thr=energy_db_thr, voiced_merge_s=voiced_merge_s)
        self.lines = [(n, t, np.asarray(a, np.float32)) for n, t, a in lines]
        self.event = (event[0], event[1], np.asarray(event[2], np.float32)) if event is not None else None
        self.reply = (reply[0], reply[1], np.asarray(reply[2], np.float32), float(reply[3])) if reply is not None and event is not None else None
        # phase plan
        plan = [("wait", "greeting")]
        for name, _, _ in self.lines[:-1]:
            plan += [("play", name), ("wait", "after_" + name), ("pause", "pause_" + name)]
        qname = self.lines[-1][0]
        plan += [("play", qname), ("answer_wait", "answer_wait")]
        if self.event is not None:
            plan += [("hold", "hold"), ("play", self.event[0])]
            if self.reply is not None:
                plan += [("reply_wait", "reply_wait"), ("play", self.reply[0])]
            plan += [("tail", "tail")]
        else:
            plan += [("clean_wait", "clean_wait")]
        self.plan = plan
        self.audio = {n: a for n, _, a in self.lines}
        self.text = {n: t for n, t, _ in self.lines}
        if self.event is not None:
            self.audio[self.event[0]] = self.event[2]
            self.text[self.event[0]] = self.event[1]
        if self.reply is not None:
            self.audio[self.reply[0]] = self.reply[2]
            self.text[self.reply[0]] = self.reply[1]
        # state
        self.i = 0                 # frames fed so far (= steps observed after observe())
        self.pi = 0                # phase index
        self.phase_start = 0       # frame index at which the current phase started
        self.play_pos = 0          # samples of the current line already fed
        self.voiced_seen = False   # since the current wait context started (a line start, or the phase start)
        self.silence_run = 0       # consecutive non-voiced frames
        self.last_voiced = -10 ** 9
        self.finished = False
        self.segments = []         # dicts: name, kind, start (frame), end (frame), flags
        self.flags = {}
        self.voiced = []           # per frame
        self.energy = []           # per frame, dB
        self.pieces = []           # per frame, text piece or ""
        self.fed = []              # frames of user audio
        self.question_end = None
        self.answer_onset = None
        self._open(0)

    # ---------------------------------------------------------------- phases
    def _cur(self):
        return self.plan[self.pi]

    def _open(self, at):
        kind, name = self._cur()
        self.phase_start = at
        self.play_pos = 0
        self.segments.append({"name": name, "kind": kind, "start": at, "end": None, "flags": []})
        if kind == "wait" and name == "greeting":
            self.voiced_seen, self.silence_run = False, 0
        if kind == "play":
            # voicing from the line start on counts for the wait that follows
            self.voiced_seen, self.silence_run = False, 0
            if name in self.silence:
                self.segments[-1]["flags"].append("silenced")
                if self.event is not None and name == self.event[0]:
                    self.flags["event_silenced"] = True
        if kind == "answer_wait":
            self.question_end = at
        if kind == "clean_wait":
            self.voiced_seen, self.silence_run = False, 0

    def _close(self, at, *flags):
        seg = self.segments[-1]
        seg["end"] = at
        seg["flags"] += [f for f in flags if f]
        for f in flags:
            if f:
                self.flags[f] = True
        self.pi += 1
        if self.pi >= len(self.plan):
            self.finished = True
        else:
            self._open(at)

    def _elapsed(self):
        return (self.i - self.phase_start) * self.fs

    # ---------------------------------------------------------------- driving
    def next_frame(self):
        """The user channel for frame self.i, or None when the dialogue is over."""
        if self.finished:
            return None
        kind, name = self._cur()
        if kind == "play":
            a = self.audio[name]
            chunk = a[self.play_pos:self.play_pos + self.frame]
            self.play_pos += self.frame
            if len(chunk) < self.frame:
                chunk = np.pad(chunk, (0, self.frame - len(chunk)))
            out = chunk.astype(np.float32) if name not in self.silence else np.zeros(self.frame, np.float32)
        else:
            out = np.zeros(self.frame, np.float32)
        self.fed.append(out)
        return out

    def observe(self, voiced: bool, piece: str = "", energy_db: float = -120.0):
        """What the model did in the frame just fed (step self.i); then decide whether the phase ends at frame self.i + 1."""
        voiced = bool(voiced)
        self.voiced.append(voiced)
        self.energy.append(float(energy_db))
        self.pieces.append(piece or "")
        if voiced:
            self.voiced_seen = True
            self.silence_run = 0
            self.last_voiced = self.i
        else:
            self.silence_run += 1
        self.i += 1
        if self.finished:
            return
        kind, name = self._cur()
        p = self.p
        el = self._elapsed()
        done_sil = self.voiced_seen and self.silence_run * self.fs >= p["done_silence_s"]
        if kind == "play":
            if self.play_pos >= len(self.audio[name]):
                flags = []
                if name == self.lines[-1][0] and voiced:
                    flags.append("talking_at_question_end")
                if self.event is not None and name == self.event[0]:
                    pass
                self._close(self.i, *flags)
                if self.event is not None and name == self.event[0]:
                    pass
        elif kind == "wait":
            if name == "greeting" and not self.voiced_seen and el >= p["greet_novoice_s"]:
                self._close(self.i, "no_greeting")
            elif name != "greeting" and not self.voiced_seen and el >= p["reply_novoice_s"]:   # nothing said to this line
                self._close(self.i, "no_reply_" + name)
            elif done_sil:
                self._close(self.i)
            elif el >= p["max_wait_s"]:
                self._close(self.i, "timeout_" + name)
        elif kind == "pause":
            if el >= p["pause_s"] - 1e-9:
                self._close(self.i)
        elif kind == "answer_wait":
            if voiced:
                self.answer_onset = self.i          # first voiced frame after the question (its end frame)
                self._close(self.i)
            elif el >= p["answer_wait_s"]:
                self.answer_onset = None
                self._close(self.i, "no_answer")
        elif kind == "hold":
            if el >= p["hold_s"] - 1e-9:
                self.flags["voiced_at_event_start"] = (self.i - 1 - self.last_voiced) * self.fs <= 0.4
                self._close(self.i)
        elif kind == "reply_wait":
            if el >= self.reply[3] - 1e-9:
                self._close(self.i)
        elif kind == "tail":
            if el >= p["tail_s"] - 1e-9:
                self._close(self.i)
        elif kind == "clean_wait":
            since_q = (self.i - self.question_end) * self.fs
            if done_sil and self.answer_onset is not None:
                self._close(self.i)
            elif since_q >= p["clean_max_s"]:
                self._close(self.i, "clean_timeout")

    # ---------------------------------------------------------------- results
    def user_audio(self) -> np.ndarray:
        return np.concatenate(self.fed) if self.fed else np.zeros(0, np.float32)

    def _spans(self, flags, merge_s):
        spans, start, last = [], None, None
        for k, v in enumerate(flags):
            if v:
                if start is None:
                    start = k
                elif (k - last - 1) * self.fs > merge_s:
                    spans.append([start, last + 1])
                    start = k
                last = k
        if start is not None:
            spans.append([start, last + 1])
        return [[round(a * self.fs, 3), round(b * self.fs, 3)] for a, b in spans]

    def words(self):
        """Moshi's text pieces grouped into words: a piece that starts with a space starts a new word; time = frame end."""
        out, cur = [], None
        for k, pc in enumerate(self.pieces):
            if not pc:
                continue
            if pc.startswith(" ") or cur is None:
                if cur:
                    out.append(cur)
                cur = {"word": pc.strip(), "start": round(k * self.fs, 3), "end": round((k + 1) * self.fs, 3)}
            else:
                cur["word"] += pc
                cur["end"] = round((k + 1) * self.fs, 3)
        if cur:
            out.append(cur)
        return [w for w in out if w["word"]]

    def timeline(self) -> dict:
        fs = self.fs
        segs = []
        for s in self.segments:
            d = {"name": s["name"], "kind": "pause" if s["kind"] == "reply_wait" else s["kind"], "start": round(s["start"] * fs, 3),
                 "end": round((s["end"] if s["end"] is not None else self.i) * fs, 3), "flags": s["flags"]}
            if s["kind"] == "play":
                d["text"] = self.text[s["name"]]
            segs.append(d)
        user = [s for s in segs if s["kind"] == "play"]
        ev = self.event[0] if self.event is not None else None
        ev_seg = next((s for s in segs if s["name"] == ev), None) if ev else None
        rp = self.reply[0] if self.reply is not None else None
        rp_seg = next((s for s in segs if s["name"] == rp), None) if rp else None
        q_seg = next((s for s in segs if s["name"] == self.lines[-1][0]), None)
        return {"frame_s": fs, "sr": self.sr, "params": self.p, "finished": self.finished,
                "duration": round(self.i * fs, 3), "segments": segs, "user": user,
                "question_end": q_seg["end"] if q_seg else None,
                "answer_onset": round(self.answer_onset * fs, 3) if self.answer_onset is not None else None,
                "event": ev, "event_start": ev_seg["start"] if ev_seg else None, "event_end": ev_seg["end"] if ev_seg else None,
                "reply": rp, "reply_start": rp_seg["start"] if rp_seg else None, "reply_end": rp_seg["end"] if rp_seg else None,
                "reply_delay_s": self.reply[3] if self.reply is not None else None,
                "silenced": sorted(self.silence),
                "flags": self.flags,
                "model_words": self.words(),
                "model_voiced_spans": self._spans(self.voiced, self.p["voiced_merge_s"]),
                "energy_spans": self._spans([e > self.p["energy_db_thr"] for e in self.energy], self.p["voiced_merge_s"]),
                "voiced_rule": "runner-defined per frame (Moshi: text token other than PAD / EPAD); energy_spans = output "
                               f"frame RMS above {self.p['energy_db_thr']} dBFS, for comparison"}


def frame_db(x: np.ndarray) -> float:
    """RMS of one output frame in dBFS."""
    x = np.asarray(x, np.float32)
    return float(20 * np.log10(np.sqrt((x ** 2).mean() + 1e-12))) if len(x) else -120.0
