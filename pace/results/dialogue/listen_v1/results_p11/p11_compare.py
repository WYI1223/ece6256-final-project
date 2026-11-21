#!/usr/bin/env python3
"""P11: seed-0 vs seed-1 of the listen adapters on the dialogue test.

Same reading as pace/scripts/dialogue_v1_table.py: a clip's score is the mean over the label files of the run
(RESPOND = 1, else 0); a script counts in a cell only when clip_checks.csv says the clip is valid. Separation =
interruption minus the mean of the four side-talk cells, per script (scripts valid in all five cells), with a
bootstrap over scripts (4,000 draws, seed 0). Seed difference = paired over scripts valid in both runs.

  python3 p11_compare.py --run NAME=LABEL_DIR,CLIP_CHECKS.csv [...] --pair NAME_A,NAME_B [...] [--md OUT.md]
"""
import argparse, csv, glob, os, random

ARMS = ["int", "st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far"]
ST = ARMS[1:]


def load(label_dir, checks):
    valid = {}
    for r in csv.DictReader(open(checks)):
        valid[(r["arm"], str(r["n"]))] = str(r.get("valid", "")).strip().lower() in ("1", "true", "yes")
    votes = {}
    files = sorted(glob.glob(os.path.join(label_dir, "behavior.*.csv")))
    for f in files:
        for r in csv.DictReader(open(f)):
            if r.get("error"):
                continue
            votes.setdefault((r["arm"], str(r["n"])), []).append(1.0 if r["label"] == "RESPOND" else 0.0)
    score = {k: sum(v) / len(v) for k, v in votes.items() if valid.get(k)}
    return score, len(files)


def per_script(score):
    ns = {n for (_, n) in score}
    out = {}
    for n in ns:
        if all((a, n) in score for a in ARMS):
            out[n] = score[("int", n)] - sum(score[(a, n)] for a in ST) / len(ST)
    return out


def boot(vals, n=4000, seed=0):
    rnd = random.Random(seed)
    m = 100 * sum(vals) / len(vals)
    ds = sorted(100 * sum(rnd.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, ds[int(0.025 * n)], ds[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    runs, out = {}, []
    out.append("| run | label files | " + " | ".join(ARMS) + " | separation (int − mean of 4 side-talk) |")
    out.append("|---" * (len(ARMS) + 3) + "|")
    for spec in a.run:
        name, rest = spec.split("=", 1)
        ld, ck = rest.split(",")
        score, nf = load(ld, ck)
        runs[name] = score
        cells = []
        for arm in ARMS:
            v = [s for (ar, _), s in score.items() if ar == arm]
            cells.append(f"{100 * sum(v) / len(v):.0f} ({len(v)})" if v else "–")
        sep = per_script(score)
        m, lo, hi = boot(list(sep.values()))
        out.append(f"| {name} | {nf} | " + " | ".join(cells) + f" | {m:+.0f} [{lo:+.0f}, {hi:+.0f}] (n = {len(sep)}) |")
    if a.pair:
        out += ["", "| pair (A − B) | scripts | separation | interruption | side-talk (mean of 4) |", "|---|---|---|---|---|"]
        for p in a.pair:
            x, y = p.split(",")
            sx, sy = per_script(runs[x]), per_script(runs[y])
            common = sorted(set(sx) & set(sy))
            d_sep = [sx[n] - sy[n] for n in common]
            d_int = [runs[x][("int", n)] - runs[y][("int", n)] for n in common]
            d_st = [sum(runs[x][(ar, n)] for ar in ST) / 4 - sum(runs[y][(ar, n)] for ar in ST) / 4 for n in common]
            f = lambda v: "{:+.0f} [{:+.0f}, {:+.0f}]".format(*boot(v))
            out.append(f"| {x} − {y} | {len(common)} | {f(d_sep)} | {f(d_int)} | {f(d_st)} |")
    text = "\n".join(out)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")


if __name__ == "__main__":
    main()
