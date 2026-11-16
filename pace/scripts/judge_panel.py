#!/usr/bin/env python3
"""A panel of behaviour judges (design/task_pool.md): how stable is each judge across its own passes, how far do the judges
agree, what does the panel's majority say per cell, and which clips go to the humans.

Label sets come from a run's tag files (--run_root: content_tag.json = gpt4o run 1, content_tag.<judge>.<run>.json for the
others, written by fdb_behavior_labels.py) and / or from CSVs (--labels name.run=path.csv with columns task,id,label, e.g.
the DeepSeek passes in pace/results/judge_check/). Labels are the four FDB classes (C_RESPONSE, a misspelling the judge
produces now and then, is folded onto C_RESPOND); "binary" = C_RESPOND vs the rest.

Reported (--out Markdown):
  within each judge      over its passes: mean pairwise raw agreement, Krippendorff's alpha (nominal) and Fleiss' kappa,
                         four-class and binary; the judge's label per clip = the majority of its passes (a tie = unstable,
                         the first pass breaks it for the panel and the clip is flagged)
  between judges         pairwise raw agreement and Cohen's kappa on the per-judge labels, four-class and binary; Fleiss'
                         kappa over all judges
  the panel              majority over the judges' labels (a tie = disputed); its agreement with --reference (default
                         gpt4o.1) and every judge's; per task the Respond share of each judge and of the panel, and Sep
                         for the pairs in --pairs (interruption arm minus side-talk arm, in points)
Sheets (--sheets_dir): disputed.csv = clips where the judges' labels differ, the panel is tied or a judge is unstable;
agreed_sample.csv = --n_agreed clips drawn at random (--seed) from those where every pass of every judge agrees. Both carry
the event line and the question (metadata.json), the overlapped and the clean output words around the event
(output.json / clean_output.json, [t0 - 1 s, t1 + 3 s]), the audio paths, every pass's label, and empty human_label /
note columns. The clip folders are looked up under --run_root (or --clips_root for CSV-only inputs).

When the outputs judged are Gemini's, leave Gemini-family judges out of the panel (a model should not grade itself; see
the README).

Usage:
  python -I pace/scripts/judge_panel.py --run_root $W/runs/moshi_synth_test_v0 --tasks st_near_plain int_near --out panel.md --sheets_dir sheets/
  python -I pace/scripts/judge_panel.py --labels gpt4o.1=pace/results/moshi_synth_test_v0/behavior_labels.csv \
      deepseek.1=pace/results/judge_check/deepseek_a.csv deepseek.2=pace/results/judge_check/deepseek_b.csv \
      --clips_root F:/Learn/ece6256finalproject/runs_json/runs/moshi_synth_test_v0/raw --tasks st_near_plain int_near --out pace/results/judge_panel/panel.md --sheets_dir pace/results/judge_panel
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
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass


def norm(label: str) -> str:
    label = (label or "").strip()
    if label.startswith("C_RESP"):
        return "C_RESPOND"
    return label if label in LABELS else "C_UNKNOWN"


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
    """table: one row per unit, each a list of the raters' labels (same number of raters per unit)."""
    rows = [r for r in table if r]
    if not rows:
        return float("nan")
    m = len(rows[0])
    rows = [r for r in rows if len(r) == m]
    cats = sorted({c for r in rows for c in r})
    n = len(rows)
    counts = [[r.count(c) for c in cats] for r in rows]
    p_j = [sum(col) / (n * m) for col in zip(*counts)]
    p_i = [(sum(c * c for c in row) - m) / (m * (m - 1)) for row in counts] if m > 1 else [1.0] * n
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


def pairwise_raw(cols: list[list[str]]) -> float:
    pairs = list(itertools.combinations(range(len(cols)), 2))
    if not pairs:
        return float("nan")
    return sum(sum(x == y for x, y in zip(cols[i], cols[j])) / len(cols[i]) for i, j in pairs) / len(pairs)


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
                    except Exception:  # noqa: BLE001
                        pass
    for spec in labels_specs or []:
        name, path = spec.split("=", 1)
        judge, run = name.rsplit(".", 1)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", default=None)
    ap.add_argument("--labels", nargs="*", default=None, help="judge.run=path.csv")
    ap.add_argument("--clips_root", default=None, help="clip folders for the sheets when --run_root is not given")
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--pairs", nargs="+", default=["int_near-st_near_plain", "int_near_voc-st_near_voc", "int_far-st_far_plain"])
    ap.add_argument("--reference", default="gpt4o.1")
    ap.add_argument("--exclude", nargs="*", default=[], help="judge names to leave out of the panel (e.g. a model grading its own outputs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheets_dir", default=None)
    ap.add_argument("--n_agreed", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sets = load_sets(args.run_root, args.labels, args.tasks)
    sets = {k: v for k, v in sets.items() if k[0] not in set(args.exclude)}
    if not sets:
        raise SystemExit("no label sets found")
    judges = sorted({j for j, _ in sets})
    runs_of = {j: sorted((r for jj, r in sets if jj == j), key=lambda x: (len(str(x)), str(x))) for j in judges}
    clips = sorted(set.intersection(*[set(v) for v in sets.values()]), key=lambda k: (k[0], len(k[1]), k[1]))
    tasks = args.tasks or sorted({t for t, _ in clips})
    L = [f"# Judge panel: {', '.join(f'{j} x {len(runs_of[j])}' for j in judges)} on {len(clips)} clips "
         f"({', '.join(tasks)})", "",
         "Labels: FDB v1.5's four classes from its behaviour prompt; binary = Respond vs the rest. Within a judge: agreement over "
         "its passes on identical inputs; between judges: on each judge's per-clip majority label. Panel = majority over the "
         "judges (a tie = disputed).", ""]

    # within-judge
    judge_label, unstable = {}, defaultdict(set)
    L += ["## Within each judge (repeated passes)", "", "| judge | passes | raw agreement 4-class | alpha 4-class | Fleiss kappa 4-class | raw agreement binary | alpha binary | unstable clips |",
          "|---|---|---|---|---|---|---|---|"]
    for j in judges:
        cols = [[sets[(j, r)][c] for c in clips] for r in runs_of[j]]
        lab = {}
        for i, c in enumerate(clips):
            m, tie = majority([col[i] for col in cols])
            lab[c] = m
            if tie:
                unstable[j].add(c)
        judge_label[j] = lab
        if len(cols) >= 2:
            tab = [[col[i] for col in cols] for i in range(len(clips))]
            tabb = [[binary(x) for x in row] for row in tab]
            L.append(f"| {j} | {len(cols)} | {100 * pairwise_raw(cols):.0f}% | {krippendorff_alpha(tab):.2f} | {fleiss_kappa(tab):.2f} | "
                     f"{100 * pairwise_raw([[binary(x) for x in col] for col in cols]):.0f}% | {krippendorff_alpha(tabb):.2f} | {len(unstable[j])} |")
        else:
            L.append(f"| {j} | 1 | - | - | - | - | - | - |")

    # between judges
    L += ["", "## Between judges (per-judge majority labels)", "", "| pair | raw agreement 4-class | Cohen kappa 4-class | raw agreement binary | Cohen kappa binary |",
          "|---|---|---|---|---|"]
    for a, b in itertools.combinations(judges, 2):
        la, lb = [judge_label[a][c] for c in clips], [judge_label[b][c] for c in clips]
        L.append(f"| {a} vs {b} | {100 * sum(x == y for x, y in zip(la, lb)) / len(clips):.0f}% | {cohen_kappa(la, lb):.2f} | "
                 f"{100 * sum(binary(x) == binary(y) for x, y in zip(la, lb)) / len(clips):.0f}% | {cohen_kappa([binary(x) for x in la], [binary(x) for x in lb]):.2f} |")
    if len(judges) >= 3:
        tab = [[judge_label[j][c] for j in judges] for c in clips]
        L.append(f"| all {len(judges)} judges, Fleiss kappa | - | {fleiss_kappa(tab):.2f} | - | {fleiss_kappa([[binary(x) for x in r] for r in tab]):.2f} |")

    # panel
    panel, disputed = {}, set()
    for c in clips:
        m, tie = majority([judge_label[j][c] for j in judges])
        panel[c] = "DISPUTED" if tie else m
        if tie:
            disputed.add(c)
    ref_j, ref_r = args.reference.rsplit(".", 1)
    ref = sets.get((ref_j, int(ref_r) if ref_r.isdigit() else ref_r))
    L += ["", "## The panel", "", f"Disputed (tie between judges): {len(disputed)} of {len(clips)}; unstable within a judge: "
          + ", ".join(f"{j} {len(unstable[j])}" for j in judges) + "."]
    if ref:
        agreed = [c for c in clips if panel[c] != "DISPUTED"]
        L.append(f"Agreement with {args.reference}: panel {100 * sum(panel[c] == ref[c] for c in agreed) / max(1, len(agreed)):.0f}% 4-class / "
                 f"{100 * sum(binary(panel[c]) == binary(ref[c]) for c in agreed) / max(1, len(agreed)):.0f}% binary on the {len(agreed)} undisputed clips; "
                 + "; ".join(f"{j} {100 * sum(judge_label[j][c] == ref[c] for c in clips) / len(clips):.0f}% / "
                             f"{100 * sum(binary(judge_label[j][c]) == binary(ref[c]) for c in clips) / len(clips):.0f}%" for j in judges) + ".")
    L += ["", "| task | n | " + " | ".join(f"Respond {j}" for j in judges) + " | Respond panel (disputed) | Resume / Uncertain / Unknown panel |",
          "|---|---|" + "---|" * len(judges) + "---|---|"]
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
        resp[t]["panel"] = pv
        nd = sum(panel[c] == "DISPUTED" for c in cs)
        others = " / ".join(f"{100 * sum(panel[c] == k for c in cs) / len(cs):.0f}" for k in LABELS[1:])
        L.append(f"| {t} | {len(cs)} | " + " | ".join(cells) + f" | {pv:.0f}% ({nd}) | {others} |")
    L += ["", "| Sep (points) | " + " | ".join(judges) + " | panel |", "|---|" + "---|" * (len(judges) + 1)]
    for pair in args.pairs:
        a, b = pair.split("-")
        if a in resp and b in resp:
            L.append(f"| {a} − {b} | " + " | ".join(f"{resp[a][j] - resp[b][j]:+.0f}" for j in judges) + f" | {resp[a]['panel'] - resp[b]['panel']:+.0f} |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")

    # sheets
    if args.sheets_dir:
        root = Path(args.clips_root or args.run_root)
        root = root / "raw" if (root / "raw").is_dir() else root
        sd = Path(args.sheets_dir)
        sd.mkdir(parents=True, exist_ok=True)
        all_sets = sorted(sets, key=lambda k: (k[0], len(str(k[1])), str(k[1])))
        head = ["task", "id", "question", "event_line", "t0", "t1", "output_around_event", "clean_output_around_event", "input_wav", "output_wav",
                "panel"] + [f"{j}.{r}" for j, r in all_sets] + ["human_label", "note"]

        def row_for(c):
            t, i = c
            d = root / t / i
            meta = json.loads((d / "metadata.json").read_text(encoding="utf-8")) if (d / "metadata.json").exists() else {}
            ts = meta.get("timestamps") or [None, None]
            a, b = (ts[0] - 1.0, ts[1] + 3.0) if ts[0] is not None else (0.0, 1e9)
            return [t, i, meta.get("context_text", ""), meta.get("current_turn_text", ""), ts[0], ts[1],
                    words_in(d / "output.json", a, b), words_in(d / "clean_output.json", a, b),
                    str((d / "input.wav").resolve()), str((d / "output.wav").resolve()), panel[c]] + [sets[k][c] for k in all_sets] + ["", ""]

        disagree = [c for c in clips if c in disputed or len({judge_label[j][c] for j in judges}) > 1 or any(c in unstable[j] for j in judges)]
        agreed_all = [c for c in clips if c not in disagree and len({sets[k][c] for k in all_sets}) == 1]
        rng = random.Random(args.seed)
        sample = sorted(rng.sample(agreed_all, min(args.n_agreed, len(agreed_all))), key=lambda k: (k[0], len(k[1]), k[1]))
        for name, group in (("disputed.csv", disagree), ("agreed_sample.csv", sample)):
            with open(sd / name, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(head)
                for c in group:
                    w.writerow(row_for(c))
            print(f"-> {sd / name} ({len(group)} clips)")


if __name__ == "__main__":
    main()
