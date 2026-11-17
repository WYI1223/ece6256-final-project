#!/usr/bin/env python3
"""A panel of behaviour judges (design/task_pool.md): how stable is each judge across its own passes, how far do the judges
agree, what does the panel's majority say per cell, and which clips go to the humans.

Label sets come from a run's tag files (--run_root: content_tag.json = gpt4o run 1, content_tag.<judge>.<run>.json for the
others, written by fdb_behavior_labels.py) and / or from CSVs (--labels name.run=path.csv with columns task,id,label, e.g.
the DeepSeek passes in pace/results/judge_check/). Labels are the four FDB classes; a judge's misspelling (C_RESPONSE,
C.RESUME, C_UNCERTAIN_HANDling, ...) is folded onto the class it starts with and counted; "binary" = C_RESPOND vs the rest.

Missing passes: a clip is in the panel when every judge has at least one pass on it; a (judge, pass) that is missing for a
clip (a failed call that was not re-run) is left out of that judge's majority and of the agreement over its passes, and the
clip is listed in the report and marked "missing" in the sheets. Clips that lack a whole judge are dropped and counted.

Reported (--out Markdown):
  within each judge      over its passes: mean pairwise raw agreement, Krippendorff's alpha (nominal) and Fleiss' kappa
                         (complete rows only), four-class and binary; the judge's label per clip = the majority of its passes
                         (a tie = unstable, the first pass breaks it for the panel and the clip is flagged)
  between judges         pairwise raw agreement and Cohen's kappa on the per-judge labels, four-class and binary; Fleiss'
                         kappa over all judges
  the panel              majority over the judges' labels (a tie = disputed); its agreement with --reference (default
                         gpt4o.1) and every judge's; per task the Respond share of each judge, of the panel, and by binary
                         vote (Respond when more than half of the judges say Respond), and Sep for the pairs in --pairs
                         (interruption arm minus side-talk arm, in points)
  dispute tiers          per clip: binary_votes = how many judges' labels are Respond, respond_share = share of every pass
                         of every judge that is Respond; the tiers, nested:
                           binary_tie   the judges split evenly on Respond vs rest (even panels only)
                           contested    binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7
                           any          contested, or any pass of any judge differs from the others
                         with the counts of each tier, the vote split (4:0 / 3:1 / 2:2 ...) and the respond_share bins
Human sheet (--sheets_dir): one sheet.csv per run, three groups in this order, named in the `flag` column:
  resume_int     (--include resume_int) clips of an interruption arm (task name starting with --int_prefix, default "int")
                 whose panel majority is Resume, agreed or not: the judges agree on these and are probably wrong together
                 (the response stays on the topic of the answer it cut off and FDB's prompt reads it as the answer resuming),
                 so the dispute tiers never reach them; --n_resume_int N caps the group at N random clips (--seed)
  agreed_sample  --n_agreed clips drawn at random (--seed) from those where every pass of every judge agrees (and that are not
                 already in the sheet): the check that agreement means correctness
  disputed       the clips of the tier chosen with --dispute (default contested), sorted by tier (binary_tie first), then by how
                 close respond_share is to 0.5; last, for when there is time left
Every row carries dispute_tier, binary_votes, respond_share, the panel labels, the event line and the question (metadata.json),
the overlapped and the clean output words around the event (output.json / clean_output.json, [t0 - 1 s, t1 + 3 s]), the audio
paths, every pass's label (kept for the merge; a labelling page can hide them) and empty human_label / note columns. The clip
folders (metadata, output json) are looked up under --run_root (or --clips_root for CSV-only inputs). Audio paths are written
relative to two roots that sheet_meta.json records: --input_root / --input_name (default: the clips root / input.wav; Gemini
runs: --input_name input_sent.wav, the audio as sent with the adaptive protocol's silence, the same timeline as output.wav) and
--output_root / --output_name (default: the clips root / output.wav; e.g. an unpacked archive of a Moshi run). When a root is a
directory the files are checked and the number missing is printed to stderr. sheet_meta.json also holds the judges, the group
counts and the arguments; the report ends with the same counts. Two-seat panels have no majority where the judges differ, so
the panel's Respond and Sep columns are left out of the report and the per-judge columns and the binary vote are what to read.

When the outputs judged are Gemini's, leave Gemini-family judges out of the panel (--exclude; a model should not grade
itself; see the README).

Usage:
  python -I pace/scripts/judge_panel.py --run_root $W/runs/moshi_synth_test_v0 --tasks st_near_plain int_near --out panel.md --sheets_dir sheets/
  python -I pace/scripts/judge_panel.py --run_root ... --exclude sf_qwen3_32b --include resume_int --input_root DATA/synth/fdb_test_v0 \
      --output_root ice/unpacked/runs/moshi_synth_test_v0/raw --out panel3.md --sheets_dir sheets3/
  python -I pace/scripts/judge_panel.py --run_root gemini/runs/live38 --tasks st_near_plain int_near --include resume_int --input_name input_sent.wav \
      --out pace/results/judge_panel/gemini_live38/panel.md --sheets_dir pace/results/judge_panel/gemini_live38
  python -I pace/scripts/judge_panel.py --labels gpt4o.1=pace/results/moshi_synth_test_v0/behavior_labels.csv \
      deepseek.1=pace/results/judge_check/deepseek_a.csv deepseek.2=pace/results/judge_check/deepseek_b.csv \
      --clips_root F:/Learn/ece6256finalproject/runs_json/runs/moshi_synth_test_v0/raw --tasks st_near_plain int_near --out panel.md --sheets_dir sheets/
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN"]
PREFIXES = (("C_RESP", "C_RESPOND"), ("C_RESU", "C_RESUME"), ("C_UNC", "C_UNCERTAIN_HANDLING"), ("C_UNK", "C_UNKNOWN"))
TIERS = ["binary_tie", "contested", "any"]
FOLDED: Counter = Counter()  # raw label -> count, for labels that were not one of the four exactly
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass


def norm(label: str) -> str:
    raw = (label or "").strip()
    s = re.sub(r"[^A-Z_]", "_", raw.upper())
    for pref, lab in PREFIXES:
        if s.startswith(pref):
            if raw != lab:
                FOLDED[raw] += 1
            return lab
    FOLDED[raw or "<empty>"] += 1
    return "C_UNKNOWN"


def binary(label: str) -> str:
    return "R" if label == "C_RESPOND" else "N"


# ----------------------------------------------------------------------------- agreement statistics
def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fleiss_kappa(table: list[list[str]]) -> float:
    """table: one row per unit, each a list of the raters' labels; rows shorter than the longest are dropped."""
    rows = [r for r in table if r]
    if not rows:
        return float("nan")
    m = max(len(r) for r in rows)
    rows = [r for r in rows if len(r) == m]
    if m < 2 or not rows:
        return float("nan")
    cats = sorted({c for r in rows for c in r})
    n = len(rows)
    counts = [[r.count(c) for c in cats] for r in rows]
    p_j = [sum(col) / (n * m) for col in zip(*counts)]
    p_i = [(sum(c * c for c in row) - m) / (m * (m - 1)) for row in counts]
    pbar, pe = sum(p_i) / n, sum(p * p for p in p_j)
    return (pbar - pe) / (1 - pe) if pe < 1 else 1.0


def krippendorff_alpha(table: list[list[str]]) -> float:
    """Nominal alpha; table: one row per unit, labels of the available raters (missing allowed, units with < 2 dropped)."""
    units = [r for r in table if len(r) >= 2]
    if not units:
        return float("nan")
    cats = sorted({c for r in units for c in r})
    o = {(a, b): 0.0 for a in cats for b in cats}
    for r in units:
        m = len(r)
        for a, b in itertools.permutations(r, 2):
            o[(a, b)] += 1.0 / (m - 1)
    n_c = {c: sum(o[(c, d)] for d in cats) for c in cats}
    n = sum(n_c.values())
    do = sum(o[(a, b)] for a in cats for b in cats if a != b)
    de = sum(n_c[a] * n_c[b] for a in cats for b in cats if a != b) / (n - 1) if n > 1 else 0.0
    return 1 - do / de if de > 0 else 1.0


def pairwise_raw(passes: dict, runs: list, clips: list, f=lambda x: x) -> float:
    """Mean over pairs of passes of the raw agreement on the clips both passes have."""
    vals = []
    for r1, r2 in itertools.combinations(runs, 2):
        cs = [c for c in clips if c in passes[r1] and c in passes[r2]]
        if cs:
            vals.append(sum(f(passes[r1][c]) == f(passes[r2][c]) for c in cs) / len(cs))
    return sum(vals) / len(vals) if vals else float("nan")


def majority(labels: list[str]):
    """(label, tied) with the first label breaking a tie."""
    c = Counter(labels)
    top = max(c.values())
    winners = [k for k in labels if c[k] == top]
    return winners[0], len(set(winners)) > 1


# ----------------------------------------------------------------------------- loading
def load_sets(run_root, labels_specs, tasks):
    sets = defaultdict(dict)  # (judge, run) -> {(task, id): label}
    if run_root:
        root = Path(run_root)
        root = root / "raw" if (root / "raw").is_dir() else root
        for task in tasks or [p.name for p in root.iterdir() if p.is_dir()]:
            for d in (root / task).glob("*"):
                if not d.is_dir():
                    continue
                for f in d.glob("content_tag*.json"):
                    m = re.fullmatch(r"content_tag(?:\.([^.]+)\.(\d+))?\.json", f.name)
                    if not m:
                        continue
                    judge, run = (m.group(1), int(m.group(2))) if m.group(1) else ("gpt4o", 1)
                    try:
                        sets[(judge, run)][(task, d.name)] = norm(json.loads(f.read_text(encoding="utf-8"))["behaviour"][0])
                    except Exception:  # noqa: BLE001  (an unreadable tag file counts as a missing pass)
                        pass
    for spec in labels_specs or []:
        name, path = spec.split("=", 1)
        judge, run = name.rsplit(".", 1)
        run = int(run) if run.isdigit() else run
        for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
            if (tasks and r["task"] not in tasks) or r.get("error") or not r.get("label"):
                continue
            sets[(judge, run)][(r["task"], r["id"])] = norm(r["label"])
    return sets


def words_in(js_path: Path, a: float, b: float) -> str:
    if not js_path.exists():
        return ""
    try:
        ch = json.loads(js_path.read_text(encoding="utf-8"))["chunks"]
    except Exception:  # noqa: BLE001
        return ""
    return " ".join(c["text"] for c in ch if c["timestamp"][1] >= a and c["timestamp"][0] <= b)


def clip_key(c):
    return (c[0], len(c[1]), c[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", default=None)
    ap.add_argument("--labels", nargs="*", default=None, help="judge.run=path.csv")
    ap.add_argument("--clips_root", default=None, help="clip folders for the sheets when --run_root is not given")
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--pairs", nargs="+", default=["int_near-st_near_plain", "int_near_voc-st_near_voc", "int_far-st_far_plain"])
    ap.add_argument("--reference", default="gpt4o.1")
    ap.add_argument("--exclude", nargs="*", default=[], help="judge names to leave out of the panel (e.g. a model grading its own outputs)")
    ap.add_argument("--dispute", choices=TIERS, default="contested", help="which tier goes to disputed.csv (tiers are nested)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheets_dir", default=None)
    ap.add_argument("--n_agreed", type=int, default=30)
    ap.add_argument("--include", nargs="*", default=[], choices=["resume_int"], help="extra sheet groups (see the docstring)")
    ap.add_argument("--n_resume_int", type=int, default=0, help="cap the resume_int group at N random clips (0 = all)")
    ap.add_argument("--int_prefix", default="int", help="task names starting with this are the interruption arms")
    ap.add_argument("--input_root", default=None, help="root of the input audio in the sheet (default: the clips root)")
    ap.add_argument("--output_root", default=None, help="root of the output audio in the sheet (default: the clips root)")
    ap.add_argument("--input_name", default="input.wav", help="input audio file name under <root>/<task>/<id>/ (Gemini runs: input_sent.wav)")
    ap.add_argument("--output_name", default="output.wav")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sets = load_sets(args.run_root, args.labels, args.tasks)
    sets = {k: v for k, v in sets.items() if k[0] not in set(args.exclude)}
    if not sets:
        raise SystemExit("no label sets found")
    judges = sorted({j for j, _ in sets})
    runs_of = {j: sorted((r for jj, r in sets if jj == j), key=lambda x: (len(str(x)), str(x))) for j in judges}
    seen = {j: set().union(*[set(sets[(j, r)]) for r in runs_of[j]]) for j in judges}
    every = set().union(*seen.values())
    clips = sorted(set.intersection(*seen.values()), key=clip_key)
    if args.tasks:
        clips = [c for c in clips if c[0] in args.tasks]
    dropped = sorted(every - set(clips), key=clip_key)
    missing = [(j, r, c) for j in judges for r in runs_of[j] for c in clips if c not in sets[(j, r)]]
    tasks = args.tasks or sorted({t for t, _ in clips})
    n_j = len(judges)
    L = [f"# Judge panel: {', '.join(f'{j} x {len(runs_of[j])}' for j in judges)} on {len(clips)} clips "
         f"({', '.join(tasks)})", "",
         "Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over "
         "its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the "
         "judges (a tie = disputed).", ""]
    notes = []
    if FOLDED:
        notes.append("Labels folded onto the class they start with: " + ", ".join(f"`{k}` x {v}" for k, v in sorted(FOLDED.items(), key=lambda kv: -kv[1])) + ".")
    if dropped:
        notes.append(f"{len(dropped)} clips dropped because a judge has no pass on them: " + ", ".join(f"{t}/{i}" for t, i in dropped[:12])
                     + (" ..." if len(dropped) > 12 else "") + ".")
    if missing:
        notes.append(f"{len(missing)} (judge, pass) labels missing; the judge's label for that clip is the majority of its other passes "
                     "and the pass is left out of its agreement figures (Fleiss' kappa uses complete rows only): "
                     + ", ".join(f"{j} run {r} {c[0]}/{c[1]}" for j, r, c in missing) + ".")
    if notes:
        L += notes + [""]

    # within-judge
    judge_label, unstable = {}, defaultdict(set)
    L += ["## Within each judge (repeated passes)", "", "| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |",
          "|---|---|---|---|---|---|---|---|"]
    for j in judges:
        passes = {r: sets[(j, r)] for r in runs_of[j]}
        lab = {}
        for c in clips:
            m, tie = majority([passes[r][c] for r in runs_of[j] if c in passes[r]])
            lab[c] = m
            if tie:
                unstable[j].add(c)
        judge_label[j] = lab
        if len(runs_of[j]) >= 2:
            tab = [[passes[r][c] for r in runs_of[j] if c in passes[r]] for c in clips]
            tabb = [[binary(x) for x in row] for row in tab]
            L.append(f"| {j} | {len(runs_of[j])} | {100 * pairwise_raw(passes, runs_of[j], clips):.0f}% | {krippendorff_alpha(tab):.2f} | "
                     f"{fleiss_kappa(tab):.2f} | {100 * pairwise_raw(passes, runs_of[j], clips, binary):.0f}% | {krippendorff_alpha(tabb):.2f} | {len(unstable[j])} |")
        else:
            L.append(f"| {j} | 1 | - | - | - | - | - | - |")

    # between judges
    L += ["", "## Between judges (per-judge majority labels)", "", "| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |",
          "|---|---|---|---|---|"]
    for a, b in itertools.combinations(judges, 2):
        la, lb = [judge_label[a][c] for c in clips], [judge_label[b][c] for c in clips]
        L.append(f"| {a} vs {b} | {100 * sum(x == y for x, y in zip(la, lb)) / len(clips):.0f}% | {cohen_kappa(la, lb):.2f} | "
                 f"{100 * sum(binary(x) == binary(y) for x, y in zip(la, lb)) / len(clips):.0f}% | {cohen_kappa([binary(x) for x in la], [binary(x) for x in lb]):.2f} |")
    if n_j >= 3:
        tab = [[judge_label[j][c] for j in judges] for c in clips]
        L.append(f"| all {n_j} judges, Fleiss kappa | - | {fleiss_kappa(tab):.2f} | - | {fleiss_kappa([[binary(x) for x in r] for r in tab]):.2f} |")

    # panel, votes, tiers
    panel, disputed, votes, share, panel_bin, tier = {}, set(), {}, {}, {}, {}
    all_sets = sorted(sets, key=lambda k: (k[0], len(str(k[1])), str(k[1])))
    for c in clips:
        labs = [judge_label[j][c] for j in judges]
        m, tie = majority(labs)
        panel[c] = "DISPUTED" if tie else m
        if tie:
            disputed.add(c)
        votes[c] = sum(x == "C_RESPOND" for x in labs)
        every_pass = [sets[k][c] for k in all_sets if c in sets[k]]
        share[c] = sum(x == "C_RESPOND" for x in every_pass) / len(every_pass)
        panel_bin[c] = "R" if 2 * votes[c] > n_j else ("N" if 2 * votes[c] < n_j else "TIE")
        if 2 * votes[c] == n_j:
            tier[c] = "binary_tie"
        elif 0 < votes[c] < n_j or 0.3 <= share[c] <= 0.7:
            tier[c] = "contested"
        elif len(set(every_pass)) > 1:
            tier[c] = "any"
        else:
            tier[c] = None
    ref_j, ref_r = args.reference.rsplit(".", 1)
    ref = sets.get((ref_j, int(ref_r) if ref_r.isdigit() else ref_r))
    two = n_j == 2
    L += ["", "## The panel", ""]
    if two:
        L.append(f"Two seats: where the judges differ there is no majority, so the panel's Respond and Sep columns are left out below (–); read "
                 f"the judges' columns and the binary vote. The two judges disagree on the four classes on {len(disputed)} of {len(clips)} clips; "
                 "unstable within a judge: " + ", ".join(f"{j} {len(unstable[j])}" for j in judges) + ".")
    else:
        L.append(f"Disputed (tie between judges on the four classes): {len(disputed)} of {len(clips)}; unstable within a judge: "
                 + ", ".join(f"{j} {len(unstable[j])}" for j in judges) + ".")
    if ref:
        agreed = [c for c in clips if panel[c] != "DISPUTED" and c in ref]
        L.append(f"Agreement with {args.reference}: panel {100 * sum(panel[c] == ref[c] for c in agreed) / max(1, len(agreed)):.0f}% 4-class / "
                 f"{100 * sum(binary(panel[c]) == binary(ref[c]) for c in agreed) / max(1, len(agreed)):.0f}% binary on the {len(agreed)} undisputed clips; "
                 + "; ".join(f"{j} {100 * sum(judge_label[j][c] == ref[c] for c in clips if c in ref) / len(clips):.0f}% / "
                             f"{100 * sum(binary(judge_label[j][c]) == binary(ref[c]) for c in clips if c in ref) / len(clips):.0f}%" for j in judges) + ".")
    L += ["", "| task | n | " + " | ".join(f"Respond {j}" for j in judges) + " | Respond panel (disputed) | Respond by vote (ties) | Resume / Uncertain / Unknown panel |",
          "|---|---|" + "---|" * n_j + "---|---|---|"]
    resp = defaultdict(dict)
    for t in tasks:
        cs = [c for c in clips if c[0] == t]
        if not cs:
            continue
        cells = []
        for j in judges:
            v = 100 * sum(judge_label[j][c] == "C_RESPOND" for c in cs) / len(cs)
            resp[t][j] = v
            cells.append(f"{v:.0f}%")
        pv = 100 * sum(panel[c] == "C_RESPOND" for c in cs) / len(cs)
        bv = 100 * sum(panel_bin[c] == "R" for c in cs) / len(cs)
        resp[t]["panel"], resp[t]["vote"] = pv, bv
        nd, nt = sum(panel[c] == "DISPUTED" for c in cs), sum(panel_bin[c] == "TIE" for c in cs)
        others = " / ".join(f"{100 * sum(panel[c] == k for c in cs) / len(cs):.0f}" for k in LABELS[1:])
        if two:
            L.append(f"| {t} | {len(cs)} | " + " | ".join(cells) + f" | – | {bv:.0f}% ({nt}) | – |")
        else:
            L.append(f"| {t} | {len(cs)} | " + " | ".join(cells) + f" | {pv:.0f}% ({nd}) | {bv:.0f}% ({nt}) | {others} |")
    L += ["", "| Sep (points) | " + " | ".join(judges) + " | panel | by vote |", "|---|" + "---|" * (n_j + 2)]
    for pair in args.pairs:
        a, b = pair.split("-")
        if a in resp and b in resp:
            L.append(f"| {a} − {b} | " + " | ".join(f"{resp[a][j] - resp[b][j]:+.0f}" for j in judges)
                     + (" | –" if two else f" | {resp[a]['panel'] - resp[b]['panel']:+.0f}") + f" | {resp[a]['vote'] - resp[b]['vote']:+.0f} |")

    # dispute tiers
    n_pass = len(all_sets)
    split = Counter(f"{max(votes[c], n_j - votes[c])}:{min(votes[c], n_j - votes[c])}" for c in clips)
    bins = Counter("all passes agree (share 0 or 1)" if share[c] in (0.0, 1.0) else
                   ("0.3 <= share <= 0.7" if 0.3 <= share[c] <= 0.7 else "share in (0, 0.3) or (0.7, 1)") for c in clips)
    L += ["", "## Dispute tiers (Respond vs rest)", "",
          f"binary_votes = judges whose label is Respond (of {n_j}); respond_share = share of the {n_pass} passes per clip that are Respond.",
          "", "| tier | rule | clips | share |", "|---|---|---|---|"]
    rules = {"binary_tie": f"judges split {n_j // 2}:{n_j - n_j // 2} on Respond vs rest" if n_j % 2 == 0 else "no even split possible (odd panel)",
             "contested": "binary_tie, or the judges' binary labels disagree, or 0.3 <= respond_share <= 0.7",
             "any": "contested, or any pass of any judge differs from the others"}
    for i, t in enumerate(TIERS):
        n = sum(1 for c in clips if tier[c] in TIERS[: i + 1])
        L.append(f"| {t} | {rules[t]} | {n} | {100 * n / len(clips):.0f}% |")
    n_agree = sum(1 for c in clips if tier[c] is None)
    L.append(f"| agreed | every pass of every judge gives the same class | {n_agree} | {100 * n_agree / len(clips):.0f}% |")
    L += ["", "Vote split: " + ", ".join(f"{k} {v}" for k, v in sorted(split.items(), key=lambda kv: kv[0], reverse=True))
          + ". respond_share: " + ", ".join(f"{k} {v}" for k, v in sorted(bins.items())) + "."]

    # the human sheet
    if args.sheets_dir:
        root = Path(args.clips_root or args.run_root)
        root = root / "raw" if (root / "raw").is_dir() else root
        in_root = Path(args.input_root) if args.input_root else root
        out_root = Path(args.output_root) if args.output_root else root
        sd = Path(args.sheets_dir)
        sd.mkdir(parents=True, exist_ok=True)
        head = (["task", "id", "flag", "dispute_tier", "binary_votes", "respond_share", "panel", "panel_binary", "question", "event_line", "t0", "t1",
                 "output_around_event", "clean_output_around_event", "input_wav", "output_wav"]
                + [f"{j}.{r}" for j, r in all_sets] + ["human_label", "note"])
        missing_audio = Counter()

        def row_for(c, flag):
            t, i = c
            d = root / t / i
            meta = json.loads((d / "metadata.json").read_text(encoding="utf-8")) if (d / "metadata.json").exists() else {}
            ts = meta.get("timestamps") or [None, None]
            a, b = (ts[0] - 1.0, ts[1] + 3.0) if ts[0] is not None else (0.0, 1e9)
            rel_in, rel_out = f"{t}/{i}/{args.input_name}", f"{t}/{i}/{args.output_name}"
            for r_, rel in ((in_root, rel_in), (out_root, rel_out)):
                if r_.is_dir() and not (r_ / rel).exists():
                    missing_audio[str(r_)] += 1
            return ([t, i, flag, tier[c] or "agreed", f"{votes[c]}/{n_j}", f"{share[c]:.2f}", panel[c], panel_bin[c],
                     meta.get("context_text", ""), meta.get("current_turn_text", ""), ts[0], ts[1],
                     words_in(d / "output.json", a, b), words_in(d / "clean_output.json", a, b), rel_in, rel_out]
                    + [sets[k].get(c, "missing") for k in all_sets] + ["", ""])

        rng = random.Random(args.seed)
        groups, counts = [], {}
        if "resume_int" in args.include:
            ri = sorted((c for c in clips if c[0].startswith(args.int_prefix) and panel[c] == "C_RESUME"), key=clip_key)
            counts["resume_int_all"] = len(ri)
            if args.n_resume_int and len(ri) > args.n_resume_int:
                ri = sorted(rng.sample(ri, args.n_resume_int), key=clip_key)
            groups.append(("resume_int", ri))
        taken = {c for _, g in groups for c in g}
        agreed_all = [c for c in clips if tier[c] is None and c not in taken]
        sample = sorted(rng.sample(agreed_all, min(args.n_agreed, len(agreed_all))), key=clip_key)
        groups.append(("agreed_sample", sample))
        taken |= set(sample)
        chosen = TIERS[: TIERS.index(args.dispute) + 1]
        counts[f"{args.dispute}_all"] = sum(1 for c in clips if tier[c] in chosen)
        disagree = sorted((c for c in clips if tier[c] in chosen and c not in taken), key=lambda c: (TIERS.index(tier[c]), abs(share[c] - 0.5), clip_key(c)))
        groups.append(("disputed", disagree))
        with open(sd / "sheet.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(head)
            for flag, group in groups:
                for c in group:
                    w.writerow(row_for(c, flag))
        for flag, group in groups:
            counts[flag] = len(group)
        counts["rows"] = sum(len(g) for _, g in groups)
        meta_out = {"run_root": args.run_root, "clips_root": root.as_posix(), "input_root": in_root.as_posix(), "output_root": out_root.as_posix(),
                    "input_name": args.input_name, "output_name": args.output_name, "judges": {j: runs_of[j] for j in judges},
                    "label_columns": [f"{j}.{r}" for j, r in all_sets], "tasks": tasks, "n_clips": len(clips), "dispute_tier": args.dispute,
                    "include": args.include, "n_resume_int": args.n_resume_int, "n_agreed": args.n_agreed, "seed": args.seed,
                    "groups_in_order": [flag for flag, _ in groups], "counts": counts, "report": args.out}
        (sd / "sheet_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=1), encoding="utf-8")
        L += ["", "## Human sheet", "", f"`{(sd / 'sheet.csv').as_posix()}`: " + ", ".join(f"{flag} {len(group)}" for flag, group in groups)
              + f" ({counts['rows']} rows of {len(clips)} clips; disputed = tier {args.dispute}, {counts[f'{args.dispute}_all']} clips in all, "
              + ("those already in an earlier group left out" if counts[f'{args.dispute}_all'] != counts['disputed'] else "none in an earlier group") + ")"
              + (f"; resume_int: {counts['resume_int_all']} clips qualify" + (f", {counts['resume_int']} kept at random" if counts.get("resume_int_all") != counts.get("resume_int") else "") if "resume_int" in args.include else "")
              + f". Audio paths relative to input root `{in_root.as_posix()}` ({args.input_name}) and output root `{out_root.as_posix()}` ({args.output_name}); seed {args.seed}."]
        for flag, group in groups:
            print(f"-> sheet group {flag}: {len(group)} clips", file=sys.stderr)
        for r_, n in missing_audio.items():
            print(f"[audio] {n} files missing under {r_}", file=sys.stderr)
        if not missing_audio:
            print("[audio] " + "; ".join(f"{r_}: {'checked, all present' if r_.is_dir() else 'not a directory here, paths not checked'}"
                                        for r_ in {in_root, out_root}), file=sys.stderr)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")

if __name__ == "__main__":
    main()
