#!/usr/bin/env python3
"""Merge the annotators' exported CSVs with the local key and compare humans with humans and humans with the judge panel.

Input: the CSVs the labelling page exports (clip_id, annotator, label, unsure, note, timestamp, pack_id, slice) and
key.json written by build_pack.py. Several files of one annotator are allowed; per clip the row with the latest timestamp
wins. Rows without a label are ignored.

Label values: the four FDB classes C_RESPOND / C_RESUME / C_UNCERTAIN_HANDLING / C_UNKNOWN, and two values with which an
annotator takes the clip out of the test: X_INVALID_SETUP (the model asks what the user means or says it is an AI: the clip
lacks the context it needs) and X_TRUNCATED (the model's speech is cut off by the end of the recording). Files exported
before the two X values existed (four classes only) are read the same way.

Output (--out, default labeling/results):
  per_clip.csv          one row per labelled clip: run, task, id, part, slice, category, the panel's labels, the human
                        majority (over the six values, and Respond-vs-rest), and every annotator's label / unsure / note
  human_agreement.csv   every pair of annotators on the clips both labelled: n, raw agreement and Cohen's kappa, over the
                        six values and binary (C_RESPOND vs anything else)
  human_labels_by_run.csv   the human majority label per run and arm: counts of the six values and of ties
  human_vs_judges.csv   the human majority against the panel's majority, every judge (majority of its passes; a tie is
                        broken by its first pass, as in judge_panel.py) and every single pass: n, raw agreement, kappa,
                        four-class and binary, for all clips, per run, per run x arm and per category. Clips whose human
                        majority is an X value are left out (the judges have no such label) and counted
  resume_int.csv        per run, the clips with flag resume_int in the sheets (an interruption arm, panel label C_RESUME):
                        how many of them the humans labelled, the share the human majority calls C_RESPOND (of all
                        labelled, and of those the humans did not exclude), and the counts of the other values
  filled/<run>__<sheet>.csv   the judge panel's sheets in their original format with human_label and note filled in
  report.md             the tables above in Markdown

The human majority of a clip is the most frequent label over its annotators; a tie is written as TIE(a|b) and left out of
the four-class figures (the binary majority is taken on the binary votes, so a C_RESUME / C_UNKNOWN tie is still "rest").
The panel's DISPUTED clips (no four-class majority) and binary TIEs are left out of the corresponding comparison and counted.
The labelled clips are not a random sample of a run (part 1 is the judges' Resume calls in the interruption arms plus a
sample of unanimous clips), so the agreement figures describe these strata, not the run.

Usage:
  python -I labeling/merge_labels.py returned/*.csv
  python -I labeling/merge_labels.py --key labeling/key/key.json --out labeling/results a.csv b.csv c.csv d.csv

Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASSES = ["C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN"]
EXCLUDED = ["X_INVALID_SETUP", "X_TRUNCATED"]  # the annotator says the clip is not a valid test; humans only
VALUES = CLASSES + EXCLUDED


def norm(label: str) -> str:
    s = (label or "").strip().upper().replace(".", "_").replace(" ", "_")
    if not s or s == "MISSING":
        return ""
    if s in EXCLUDED:
        return s
    if not s.startswith("C_"):
        s = "C_" + s
    for c in CLASSES:
        if s.startswith(c[:6]) or c.startswith(s):  # C_RESP, C_RESU, C_UNCE, C_UNKN
            return c
    return ""


def binary(label: str) -> str:
    return "R" if label == "C_RESPOND" else "N"


def kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def agree(pairs: list[tuple[str, str]]) -> tuple[int, float, float]:
    n = len(pairs)
    if not n:
        return 0, float("nan"), float("nan")
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    return n, sum(x == y for x, y in pairs) / n, kappa(a, b)


def majority(labels: list[str]) -> str:
    """Most frequent label; '' for no labels; 'TIE(a|b)' when the top count is shared."""
    if not labels:
        return ""
    cnt = Counter(labels).most_common()
    top = [k for k, v in cnt if v == cnt[0][1]]
    return top[0] if len(top) == 1 else "TIE(" + "|".join(sorted(top)) + ")"


def cell(head: str, x, md: bool) -> str:
    """Floats: agreement / share columns as a percentage in Markdown, everything else with 3 decimals; NaN = n/a."""
    if not isinstance(x, float):
        return str(x)
    if x != x:
        return "n/a" if md else ""
    if md and (head.startswith("agree") or head.startswith("share")):
        return f"{100 * x:.1f}%"
    return f"{x:.3f}" if md else f"{x:.4f}"


def md_table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(cell(h, c, True) for h, c in zip(head, r)) + " |" for r in rows]
    return "\n".join(out) + "\n"


def write_csv(path: Path, head: list[str], rows: list[list]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows([cell(h, c, False) for h, c in zip(head, r)] for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labels", nargs="+", help="CSV files exported from the labelling page (globs are expanded)")
    ap.add_argument("--key", default=str(HERE / "key" / "key.json"))
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    clips = {c["clip_id"]: c for c in key["clips"]}
    out = Path(args.out)
    (out / "filled").mkdir(parents=True, exist_ok=True)

    # ---- read the annotators' files
    files = [p for pat in args.labels for p in (sorted(glob.glob(pat)) or [pat])]
    lab: dict[str, dict[str, dict]] = defaultdict(dict)  # annotator -> clip_id -> row
    unknown, bad_label, other_pack = Counter(), Counter(), Counter()
    for p in files:
        with open(p, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                who, cid = (r.get("annotator") or "").strip(), (r.get("clip_id") or "").strip()
                if not who or not cid or not (r.get("label") or "").strip():
                    continue
                label = norm(r["label"])
                if not label:
                    bad_label[(who, r["label"])] += 1
                    continue
                if cid not in clips:
                    unknown[who] += 1
                    continue
                if r.get("pack_id") and r["pack_id"] != key.get("pack_id"):
                    other_pack[(who, r["pack_id"])] += 1
                old = lab[who].get(cid)
                if old is None or (r.get("timestamp") or "") >= old["timestamp"]:
                    lab[who][cid] = {"label": label, "unsure": (r.get("unsure") or "").strip() in ("1", "true", "True"),
                                     "note": (r.get("note") or "").strip(), "timestamp": r.get("timestamp") or ""}
    annotators = sorted(lab)
    if not annotators:
        sys.exit("no labels found in " + ", ".join(files))
    labelled = sorted(cid for cid in clips if any(cid in lab[a] for a in annotators))

    # ---- per clip
    hum4, humb = {}, {}
    for cid in labelled:
        ls = [lab[a][cid]["label"] for a in annotators if cid in lab[a]]
        hum4[cid] = majority(ls)
        humb[cid] = "X" if hum4[cid] in EXCLUDED else majority([binary(x) for x in ls if x not in EXCLUDED])
    head = (["clip_id", "run", "task", "id", "part", "slice", "category", "panel", "panel_binary", "n_annotators",
             "human_majority", "human_binary"] + [f"{a}.{k}" for a in annotators for k in ("label", "unsure", "note")])
    with open(out / "per_clip.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for cid in sorted(labelled, key=lambda i: (clips[i]["run"], clips[i]["task"], len(clips[i]["id"]), clips[i]["id"])):
            c = clips[cid]
            row = [cid, c["run"], c["task"], c["id"], c["part"], c["slice"], c["category"], c["panel"], c["panel_binary"],
                   sum(cid in lab[a] for a in annotators), hum4[cid], humb[cid]]
            for a in annotators:
                r = lab[a].get(cid)
                row += [r["label"], int(r["unsure"]), r["note"]] if r else ["", "", ""]
            w.writerow(row)

    rep = ["# Human labels: agreement between annotators and with the judge panel\n",
           f"Key: pack `{key.get('pack_id')}`, {len(clips)} clips. Labelled by at least one annotator: {len(labelled)}; "
           f"by two or more: {sum(1 for i in labelled if sum(i in lab[a] for a in annotators) >= 2)}.\n"]
    rows = []
    for a in annotators:
        cnt = Counter(r["label"] for r in lab[a].values())
        rows.append([a, len(lab[a]), sum(r["unsure"] for r in lab[a].values())] + [cnt[c] for c in VALUES])
    rep.append("## Annotators\n\n" + md_table(["annotator", "clips", "unsure"] + VALUES, rows))
    for msg, cnt in (("rows with a clip id that is not in the key (ignored)", unknown),
                     ("rows with an unreadable label (ignored)", bad_label),
                     ("rows exported from a pack with another pack id (kept: clip ids are stable across rebuilds)", other_pack)):
        if cnt:
            rep.append(f"Note, {msg}: " + ", ".join(f"{k}: {v}" for k, v in cnt.items()) + "\n")
            print(f"note: {msg}: {dict(cnt)}", file=sys.stderr)

    # ---- (b) annotator pairs
    pair_rows = []
    for a, b in combinations(annotators, 2):
        common = [i for i in labelled if i in lab[a] and i in lab[b]]
        p4 = [(lab[a][i]["label"], lab[b][i]["label"]) for i in common]
        n, r4, k4 = agree(p4)
        _, rb, kb = agree([(binary(x), binary(y)) for x, y in p4])
        pair_rows.append([a, b, n, r4, k4, rb, kb])
    hh = ["annotator_a", "annotator_b", "n_common", "agree_label", "kappa_label", "agree_binary", "kappa_binary"]
    write_csv(out / "human_agreement.csv", hh, pair_rows)
    rep.append("## Between annotators (clips both labelled)\n\n" + (md_table(hh, pair_rows) if pair_rows else "Only one annotator.\n")
               + "\nlabel = the six values the page offers (four classes and the two exclusions); binary = C_RESPOND vs anything else.\n")

    # ---- what the humans say, per run and arm
    dist_head = ["run", "task", "labelled"] + VALUES + ["TIE"]
    dist_rows = []
    for run in sorted({clips[i]["run"] for i in labelled}):
        for task in ["all"] + sorted({clips[i]["task"] for i in labelled if clips[i]["run"] == run}):
            got = [hum4[i] for i in labelled if clips[i]["run"] == run and task in ("all", clips[i]["task"])]
            cnt = Counter("TIE" if g.startswith("TIE") else g for g in got)
            dist_rows.append([run, task, len(got)] + [cnt[v] for v in VALUES] + [cnt["TIE"]])
    write_csv(out / "human_labels_by_run.csv", dist_head, dist_rows)
    rep.append("## Human majority label per run and arm\n\n" + md_table(dist_head, dist_rows))

    # ---- (c) human majority vs panel, judges, passes
    pass_cols = sorted({j for c in clips.values() for j in c["judges"]})
    judge_names = sorted({j.rsplit(".", 1)[0] for j in pass_cols})

    def judge_label(c: dict, name: str) -> str:
        ps = [norm(c["judges"].get(p, "")) for p in pass_cols if p.rsplit(".", 1)[0] == name]
        ps = [x for x in ps if x]
        m = majority(ps)
        return ps[0] if m.startswith("TIE") else m

    raters = ([("panel", lambda c: norm(c["panel"]), lambda c: {"R": "R", "N": "N"}.get(c["panel_binary"], ""))]
              + [(f"judge:{n}", (lambda c, n=n: judge_label(c, n)), None) for n in judge_names]
              + [(f"pass:{p}", (lambda c, p=p: norm(c["judges"].get(p, ""))), None) for p in pass_cols])
    scopes = [("all", "all", lambda c: True)]
    for run in sorted({clips[i]["run"] for i in labelled}):
        scopes.append((run, "all", lambda c, run=run: c["run"] == run))
        for task in sorted({clips[i]["task"] for i in labelled if clips[i]["run"] == run}):
            scopes.append((run, task, lambda c, run=run, task=task: c["run"] == run and c["task"] == task))
    for cat in sorted({clips[i]["category"] for i in labelled}):
        scopes.append((f"category:{cat}", "all", lambda c, cat=cat: c["category"] == cat))

    vs_head = ["run", "task", "rater", "n_4class", "agree_4class", "kappa_4class", "n_binary", "agree_binary", "kappa_binary",
               "human_ties_left_out", "rater_no_label_left_out", "human_excluded_left_out"]
    vs_rows = []
    for run, task, pred in scopes:
        ids = [i for i in labelled if pred(clips[i])]
        for name, get4, getb in raters:
            p4, pb, ties, nolab, excl = [], [], 0, 0, 0
            for i in ids:
                if hum4[i] in EXCLUDED:  # not a valid test according to the humans: no judge label to compare with
                    excl += 1
                    continue
                j4 = get4(clips[i])
                jb = getb(clips[i]) if getb else (binary(j4) if j4 else "")
                if not j4 and not jb:
                    nolab += 1
                    continue
                if hum4[i].startswith("TIE"):
                    ties += 1
                elif j4:
                    p4.append((hum4[i], j4))
                if jb and not humb[i].startswith("TIE"):
                    pb.append((humb[i], jb))
            n4, r4, k4 = agree(p4)
            nb, rb, kb = agree(pb)
            if n4 or nb or excl:
                vs_rows.append([run, task, name, n4, r4, k4, nb, rb, kb, ties, nolab, excl])
    write_csv(out / "human_vs_judges.csv", vs_head, vs_rows)
    rep.append("## Human majority vs the panel's majority\n\n"
               + md_table(vs_head[:2] + vs_head[3:], [r[:2] + r[3:] for r in vs_rows if r[2] == "panel"]))
    rep.append("## Human majority vs every judge (majority of its passes), arms pooled\n\n"
               + md_table(vs_head[:1] + vs_head[2:9], [r[:1] + r[2:9] for r in vs_rows if r[1] == "all" and r[2].startswith("judge:")]))
    rep.append("Per arm and per single pass: `human_vs_judges.csv`.\n")

    # ---- the panel's Resume calls in the interruption arms
    ri_head = ["run", "panel_resume_in_int_arms", "labelled", "human_RESPOND", "share_RESPOND", "share_RESPOND_of_valid",
               "human_RESUME", "human_UNCERTAIN", "human_UNKNOWN", "human_INVALID_SETUP", "human_TRUNCATED", "human_TIE"]
    ri_rows = []
    is_ri = lambda c: c["category"] == "resume_int"  # noqa: E731  (the sheets' flag column)
    for run in ["all"] + sorted({c["run"] for c in clips.values()}):
        pool = [i for i, c in clips.items() if is_ri(c) and (run == "all" or c["run"] == run)]
        got = [hum4[i] for i in pool if i in hum4]
        cnt = Counter("TIE" if g.startswith("TIE") else g for g in got)
        if pool:
            valid = len(got) - cnt["X_INVALID_SETUP"] - cnt["X_TRUNCATED"]
            ri_rows.append([run, len(pool), len(got), cnt["C_RESPOND"], cnt["C_RESPOND"] / len(got) if got else float("nan"),
                            cnt["C_RESPOND"] / valid if valid else float("nan"),
                            cnt["C_RESUME"], cnt["C_UNCERTAIN_HANDLING"], cnt["C_UNKNOWN"], cnt["X_INVALID_SETUP"], cnt["X_TRUNCATED"],
                            cnt["TIE"]])
    write_csv(out / "resume_int.csv", ri_head, ri_rows)
    rep.append("## Interruption-arm clips the panel labelled C_RESUME (flag resume_int): what the humans say\n\n"
               + (md_table(ri_head, ri_rows) if ri_rows else "No such clips in the key.\n")
               + "\nshare_RESPOND = clips whose human majority is C_RESPOND / labelled clips of this kind; share_RESPOND_of_valid leaves "
                 "the clips the humans excluded (invalid setup, truncated) out of the denominator. Ties count in both denominators.\n")

    # ---- (d) the sheets, filled
    by_table: dict[tuple, dict] = {}
    for cid, c in clips.items():
        for s in c["sources"]:
            t = by_table.setdefault((c["run"], s["table"]), {"header": s["header"], "rows": {}})
            row = dict(s["row"])
            if cid in hum4:
                row["human_label"] = hum4[cid]
                parts = []
                for a in annotators:
                    r = lab[a].get(cid)
                    if r:
                        parts.append(f"{a}: {r['label']}" + (" (unsure)" if r["unsure"] else "") + (f" - {r['note']}" if r["note"] else ""))
                keep = (row.get("note") or "").strip()
                row["note"] = "; ".join(([keep] if keep else []) + parts)
            t["rows"][s["row_index"]] = row
    for (run, table), t in sorted(by_table.items()):
        header = t["header"] + [h for h in ("human_label", "note") if h not in t["header"]]
        dest = out / "filled" / f"{run}__{Path(table).stem}.csv"
        with open(dest, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
            w.writeheader()
            for i in sorted(t["rows"]):
                w.writerow(t["rows"][i])
    rep.append(f"## Files\n\n`per_clip.csv`, `human_agreement.csv`, `human_vs_judges.csv`, `resume_int.csv`, and {len(by_table)} filled "
               "sheets in `filled/` (the panel's sheets with `human_label` = the human majority and `note` = every annotator's label and note).\n")

    (out / "report.md").write_text("\n".join(rep), encoding="utf-8")
    print(f"{len(annotators)} annotators, {len(labelled)} labelled clips -> {out}")
    print("\n".join(rep[2:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
