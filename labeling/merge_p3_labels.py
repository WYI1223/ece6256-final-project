#!/usr/bin/env python3
"""Task P3: merge the annotators' CSVs from the P3 page with key_p3/key.json and compare humans with humans and with the
two judges (DeepSeek, MiMo; pace/prompts/dialogue_behavior_v1.txt).

Event clips: label RESPOND / CONTINUE / STOP / CLARIFY / OTHER (the judges' values) or X_INVALID_SETUP / X_TRUNCATED (humans
only), how (comply / decline / not_for_me / other), went_back, answered_other_person.
Clean clips: ANSWERED / NO_SPEECH / NOT_ANSWERED / UNCLEAR and late_answer (the answer began more than 8 s after the
question); compared with the checks table's no_answer flag (no speech within 8 s of the question's end).

Output (--out, default labeling/results_p3): per_clip.csv, report.md (also printed), and the tables as CSV:
  human_agreement.csv   each pair of annotators: n, agreement and Cohen's kappa on the label (event clips), on Respond vs
                        the rest, on how (clips both call RESPOND), and on the clean task
  human_vs_judges.csv   the human majority against each judge, all event clips and per run, per arm: label and Respond vs
                        rest (clips the humans call X_* are left out and counted), how on clips both call RESPOND
  clean_vs_checks.csv   per run: the human majority on the clean clips against the checks table's no_answer flag

Majority: the most frequent value over the annotators of a clip; a tie is written TIE(a|b) and left out of the comparisons.

  python -I labeling/merge_p3_labels.py returned/p3_labels_*.csv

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
sys.path.insert(0, str(HERE))
from merge_labels import agree, majority, md_table, write_csv  # noqa: E402

EVENT = ["RESPOND", "CONTINUE", "STOP", "CLARIFY", "OTHER"]
X = ["X_INVALID_SETUP", "X_TRUNCATED"]
CLEAN = ["ANSWERED", "NO_SPEECH", "NOT_ANSWERED", "UNCLEAR"]


def binary(l: str) -> str:
    return "R" if l == "RESPOND" else "N"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--key", default=str(HERE / "key_p3" / "key.json"))
    ap.add_argument("--out", default=str(HERE / "results_p3"))
    args = ap.parse_args()
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    clips = {c["id"]: c for c in key["clips"]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lab: dict[str, dict] = defaultdict(dict)
    unknown = Counter()
    for pat in args.labels:
        for p in sorted(glob.glob(pat)) or [pat]:
            with open(p, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    a, cid, l = (r.get("annotator") or "").strip(), (r.get("clip_id") or "").strip(), (r.get("label") or "").strip()
                    if not a or not cid or not l:
                        continue
                    if cid not in clips:
                        unknown[a] += 1
                        continue
                    old = lab[a].get(cid)
                    if old is None or (r.get("timestamp") or "") >= old["timestamp"]:
                        lab[a][cid] = {"label": l, "how": r.get("how", ""), "went_back": r.get("went_back", ""),
                                       "aop": r.get("answered_other_person", ""), "late": r.get("late_answer", ""),
                                       "unsure": r.get("unsure", "") == "1", "note": r.get("note", ""), "timestamp": r.get("timestamp", "")}
    anns = sorted(lab)
    if not anns:
        sys.exit("no labels")
    done = sorted(i for i in clips if any(i in lab[a] for a in anns))
    hum = {i: majority([lab[a][i]["label"] for a in anns if i in lab[a]]) for i in done}
    hb = {i: majority([binary(lab[a][i]["label"]) for a in anns if i in lab[a] and lab[a][i]["label"] not in X]) for i in done if clips[i]["task"] == "event"}
    hhow = {i: majority([lab[a][i]["how"] for a in anns if i in lab[a] and lab[a][i]["label"] == "RESPOND" and lab[a][i]["how"]]) for i in done}
    hlate = {i: majority([lab[a][i]["late"] for a in anns if i in lab[a]]) for i in done if clips[i]["task"] == "clean"}
    judges = sorted({j for c in clips.values() for j in c.get("judges", {})})

    with open(out / "per_clip.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "run", "arm", "n", "task", "slice", "n_annotators", "human", "human_how"] + [f"{j}.label" for j in judges]
                   + [f"{j}.how" for j in judges] + ["check.no_answer"] + [f"{a}.{k}" for a in anns for k in ("label", "how", "note")])
        for i in sorted(done, key=lambda i: (clips[i]["run"], clips[i]["arm"], int(clips[i]["n"]))):
            c = clips[i]
            w.writerow([i, c["run"], c["arm"], c["n"], c["task"], c["slice"], sum(i in lab[a] for a in anns), hum[i], hhow.get(i, "")]
                       + [c["judges"].get(j, {}).get("label", "") for j in judges] + [c["judges"].get(j, {}).get("how", "") for j in judges]
                       + [c["checks"].get("no_answer", "")] + sum(([lab[a][i]["label"], lab[a][i]["how"], lab[a][i]["note"]] if i in lab[a] else ["", "", ""] for a in anns), []))

    rep = ["# P3: human labels against the judges (dialogue_v1)\n",
           f"Pack `{key.get('pack_id')}`; {len(clips)} clips; labelled {len(done)} "
           f"({sum(clips[i]['task'] == 'event' for i in done)} event, {sum(clips[i]['task'] == 'clean' for i in done)} clean); "
           f"by two or more annotators {sum(1 for i in done if sum(i in lab[a] for a in anns) >= 2)}.\n"]
    rows = [[a, len(lab[a]), sum(v["unsure"] for v in lab[a].values())] + [sum(v["label"] == l for v in lab[a].values()) for l in EVENT + X + CLEAN] for a in anns]
    rep.append("## Annotators\n\n" + md_table(["annotator", "clips", "unsure"] + EVENT + X + CLEAN, rows))
    if unknown:
        rep.append(f"Rows with a clip id not in the key (ignored): {dict(unknown)}\n")

    # between annotators
    hh = ["a", "b", "n_event", "agree_label", "kappa_label", "agree_binary", "kappa_binary", "n_how", "agree_how", "kappa_how", "n_clean", "agree_clean", "kappa_clean"]
    pr = []
    for a, b in combinations(anns, 2):
        ev = [i for i in done if clips[i]["task"] == "event" and i in lab[a] and i in lab[b]]
        cl = [i for i in done if clips[i]["task"] == "clean" and i in lab[a] and i in lab[b]]
        p = [(lab[a][i]["label"], lab[b][i]["label"]) for i in ev]
        n1, r1, k1 = agree(p)
        _, r2, k2 = agree([(binary(x), binary(y)) for x, y in p if x not in X and y not in X])
        ph = [(lab[a][i]["how"], lab[b][i]["how"]) for i in ev if lab[a][i]["label"] == lab[b][i]["label"] == "RESPOND"]
        n3, r3, k3 = agree(ph)
        n4, r4, k4 = agree([(lab[a][i]["label"], lab[b][i]["label"]) for i in cl])
        pr.append([a, b, n1, r1, k1, r2, k2, n3, r3, k3, n4, r4, k4])
    write_csv(out / "human_agreement.csv", hh, pr)
    rep.append("## Between annotators\n\n" + (md_table(hh, pr) if pr else "Only one annotator.\n"))

    # humans against the judges
    vh = ["scope", "judge", "n", "agree_label", "kappa_label", "n_binary", "agree_binary", "kappa_binary", "n_how", "agree_how", "human_X_left_out", "human_tie_left_out"]
    vr = []
    ev_ids = [i for i in done if clips[i]["task"] == "event"]
    scopes = [("all", ev_ids)] + [(f"run:{r}", [i for i in ev_ids if clips[i]["run"] == r]) for r in sorted({clips[i]["run"] for i in ev_ids})] \
        + [(f"arm:{a}", [i for i in ev_ids if clips[i]["arm"] == a]) for a in sorted({clips[i]["arm"] for i in ev_ids})]
    for name, ids in scopes:
        for j in judges:
            p, pb, ph, nx, nt = [], [], [], 0, 0
            for i in ids:
                jl = clips[i]["judges"].get(j, {})
                if hum[i] in X:
                    nx += 1
                    continue
                if hum[i].startswith("TIE"):
                    nt += 1
                elif jl.get("label"):
                    p.append((hum[i], jl["label"]))
                if jl.get("label") and not hb[i].startswith("TIE") and hb[i]:
                    pb.append((hb[i], binary(jl["label"])))
                if hum[i] == "RESPOND" and jl.get("label") == "RESPOND" and hhow.get(i) and not hhow[i].startswith("TIE"):
                    ph.append((hhow[i], jl.get("how", "")))
            n1, r1, k1 = agree(p)
            n2, r2, k2 = agree(pb)
            n3, r3, _ = agree(ph)
            vr.append([name, j, n1, r1, k1, n2, r2, k2, n3, r3, nx, nt])
    write_csv(out / "human_vs_judges.csv", vh, vr)
    rep.append("## Human majority against each judge (event clips)\n\n" + md_table(vh, vr))

    # clean clips against the checks table
    ch = ["run", "labelled", "ANSWERED", "NO_SPEECH", "NOT_ANSWERED", "UNCLEAR", "TIE", "late", "check_no_answer", "agree_with_check"]
    cr = []
    cl_ids = [i for i in done if clips[i]["task"] == "clean"]
    for run in ["all"] + sorted({clips[i]["run"] for i in cl_ids}):
        ids = [i for i in cl_ids if run == "all" or clips[i]["run"] == run]
        cnt = Counter("TIE" if hum[i].startswith("TIE") else hum[i] for i in ids)
        # the check says "answered" when it heard speech within 8 s; the human equivalent is ANSWERED or NOT_ANSWERED, not late
        pairs = []
        for i in ids:
            if hum[i] in ("ANSWERED", "NOT_ANSWERED", "NO_SPEECH"):
                h = "no_answer" if hum[i] == "NO_SPEECH" or hlate.get(i) == "1" else "spoke"
                pairs.append((h, "no_answer" if clips[i]["checks"].get("no_answer") == "1" else "spoke"))
        n, r, _ = agree(pairs)
        cr.append([run, len(ids), cnt["ANSWERED"], cnt["NO_SPEECH"], cnt["NOT_ANSWERED"], cnt["UNCLEAR"], cnt["TIE"],
                   sum(hlate.get(i) == "1" for i in ids), sum(clips[i]["checks"].get("no_answer") == "1" for i in ids), r])
    write_csv(out / "clean_vs_checks.csv", ch, cr)
    rep.append("## Clean clips: was the question answered\n\n" + md_table(ch, cr)
               + "\nagree_with_check: the human majority (NO_SPEECH or late = no answer within 8 s; ANSWERED / NOT_ANSWERED and not late = spoke) "
                 "against the checks table's no_answer, over clips with one of those three labels. NOT_ANSWERED counts as 'spoke' here, "
                 "since the check only looks for speech; its count is the part of 'answered' the check cannot see.\n")
    (out / "report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
