"""The branching scripts ("trees", design/dialogue_test.md 41 / 42) played under the rules of the 85 same-words pairs (the
"ambiguity" mode of dialogue_sched.py, design section 22), for design 42.1. DialogueScheduler itself is not changed: this subclass
builds a different plan and handles two new phase kinds; every other phase keeps the parent's code.

Why a new plan: in the 85 pairs the other person speaks at most once, right after the last warm-up line. A tree leaf can have the
other person speak in the middle (L6: the user asks the other person, who answers, then the user hands the floor to the assistant;
the "mentions the assistant" line of the prefix with the other person's acknowledgement). Items, in order (the assistant's own turns
are not items: the model speaks for itself):
    ("user", name, text, audio)   a user line
    ("other", name, text, audio)  the other person's line, always right after a user line
Plan: greeting wait; then per user line
    - the last user line before the event: play it; if the other person speaks next, reply_wait (delay_s) + play that line (the
      parent's reply); then quiet_wait (parent: the previous speaker done and the model quiet quiet_s; cap quiet_cap_s), the event, tail
      -> exactly the 85 pairs' layout for L1 (A of the follow-up kind), L2 (B), L3 / L4 (the announced kind)
    - a user line followed by the other person's line: play it, "mid_reply_wait" (delay_s), play the other's line, "mid_quiet" (the
      model quiet quiet_s after the other's line; cap quiet_cap_s, flag "mid_quiet_cap_<name>")
    - any other user line: play, wait (the model answers; parent rules), pause (parent)
The scheduler runs in the parent's "ambiguity" mode (so the timeline and pace/scripts/dialogue_checks.py treat a tree clip like an 85-pair
clip: valid = tail_full, spoke_after_event = >= 0.5 s of voiced text stream in the 10 s after the event); the timeline adds
"tree_plan": True and "mid_lines" (the other person's lines in the middle: name, text, start, end).
"""
from __future__ import annotations

import numpy as np

from dialogue_sched import DialogueScheduler


class TreeScheduler(DialogueScheduler):
    def __init__(self, items, event, delay_s=1.0, **kw):
        items = [(w, n, t, np.asarray(a, np.float32)) for w, n, t, a in items]
        users = [k for k, it in enumerate(items) if it[0] == "user"]
        if not users:
            raise ValueError("a tree clip needs at least one user line before the event")
        for k, it in enumerate(items):
            if it[0] == "other" and (k == 0 or items[k - 1][0] != "user"):
                raise ValueError(f"the other person's line {it[1]} must follow a user line")
        last = users[-1]
        final_reply = items[last + 1] if last + 1 < len(items) else None
        if last + 2 < len(items):
            raise ValueError("nothing may follow the other person's reply to the last user line")
        lines = [(n, t, a) for w, n, t, a in items if w == "user"]
        reply = (final_reply[1], final_reply[2], final_reply[3], float(delay_s)) if final_reply is not None else None
        kw = dict(kw)
        kw["mode"] = "ambiguity"
        super().__init__(lines, event, reply=reply, **kw)
        self.delay_s = float(delay_s)
        plan = [("wait", "greeting")]
        self.mid = {}
        k = 0
        while k < len(items):
            w, n, t, a = items[k]
            if w != "user":
                k += 1
                continue
            plan.append(("play", n))
            nxt = items[k + 1] if k + 1 < len(items) else None
            if k == last:
                if nxt is not None:
                    plan += [("reply_wait", "reply_wait"), ("play", nxt[1])]
                plan += [("quiet_wait", "quiet_wait"), ("play", self.event[0]), ("tail", "tail")]
                break
            if nxt is not None and nxt[0] == "other":
                plan += [("mid_reply_wait", "rw_" + nxt[1]), ("play", nxt[1]), ("mid_quiet", "mq_" + nxt[1])]
                self.mid[nxt[1]] = nxt[2]
                k += 2
                continue
            plan += [("wait", "after_" + n), ("pause", "pause_" + n)]
            k += 1
        for w, n, t, a in items:
            self.audio[n] = a
            self.text[n] = t
        self.plan = plan
        # restart the state on the new plan (the parent opened its own first phase, also the greeting wait)
        self.pi, self.segments, self.flags = 0, [], {}
        self._open(0)

    def observe(self, voiced: bool, piece: str = "", energy_db: float = -120.0):
        if self.finished or self._cur()[0] not in ("mid_reply_wait", "mid_quiet"):
            return super().observe(voiced, piece, energy_db)
        voiced = bool(voiced)                       # the parent's bookkeeping, unchanged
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
        kind, name = self._cur()
        el = self._elapsed()
        p = self.p
        if kind == "mid_reply_wait":
            if el >= self.delay_s - 1e-9:
                self._close(self.i)
        else:                                       # mid_quiet: the model quiet quiet_s after the other person's line
            if el >= p["quiet_s"] - 1e-9 and self.silence_run * self.fs >= p["quiet_s"] - 1e-9:
                self._close(self.i)
            elif el >= p["quiet_cap_s"] - 1e-9:
                self._close(self.i, "mid_quiet_cap_" + name[3:])

    def timeline(self) -> dict:
        tl = super().timeline()
        for s in tl["segments"]:
            if s["kind"] in ("mid_reply_wait", "mid_quiet"):
                s["kind"] = "pause"
        tl["tree_plan"] = True
        tl["mid_lines"] = [{"name": s["name"], "text": s.get("text"), "start": s["start"], "end": s["end"]}
                           for s in tl["segments"] if s["kind"] == "play" and s["name"] in self.mid]
        return tl
