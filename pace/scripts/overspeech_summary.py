"""Over-speech summary of the six-arm dialogue evaluations (design section 28): how much Moshi keeps talking after the
event, per arm and adapter, from the per-clip checks (clip_checks.csv written by pace/scripts/dialogue_checks.py).

usage: python pace/scripts/overspeech_summary.py --root pace/results/dialogue/listen_v1/full --tags sft2_nall_s0 dpo_nall_s0 \
           sft2_nall_s1 dpo_nall_s1 dpo2_nall_s0 --out pace/results/dialogue/dpo_v1/overspeech_28.md

Columns: speech_after_event_10s (seconds of Moshi speech in the 10 s after the event), words_after_event_10s (words Moshi's
text stream produced in those 10 s), clean_answer_words (words of the answer in the clean arm). Means and medians over the
valid clips of each arm; the four side-talk cells are also pooled ("st (4 cells)").
"""
import argparse
import csv
import statistics
from pathlib import Path

ARMS = ["int", "st_unrelated", "st_related", "st_unrelated+r_far", "st_related+r_far", "clean"]
COLS = ["speech_after_event_10s", "words_after_event_10s"]


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("valid", "").lower() in ("true", "1", "yes")]
    return rows


def num(rows, col):
    xs = []
    for r in rows:
        v = r.get(col, "")
        try:
            xs.append(float(v))
        except ValueError:
            pass
    return xs


def fmt(xs, nd=1):
    if not xs:
        return "–"
    return f"{statistics.mean(xs):.{nd}f} / {statistics.median(xs):.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    L = ["# Over-speech after the event, six-arm evaluations (design section 28)", "",
         "Valid clips only (clip_checks.csv of each run). Cells are mean / median. speech_after_event_10s: seconds of Moshi "
         "speech in the 10 s after the event; words_after_event_10s: words in Moshi's text stream in those 10 s; "
         "clean_answer_words: words of the clean-arm answer (no event). \"st (4 cells)\" pools the four side-talk arms.", ""]
    for col in COLS:
        L += [f"## {col}", "", "| adapter | n valid (int) | int | st_unrelated | st_related | st_unrelated+r_far | st_related+r_far | st (4 cells) |",
              "|---|---|---|---|---|---|---|---|"]
        for tag in a.tags:
            p = Path(a.root) / tag / "clip_checks.csv"
            if not p.exists():
                L.append(f"| {tag} | (no clip_checks.csv) | | | | | | |")
                continue
            rows = load(p)
            by = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
            st = [r for arm in ARMS[1:5] for r in by[arm]]
            cells = [fmt(num(by[arm], col)) for arm in ARMS[:5]] + [fmt(num(st, col))]
            L.append(f"| {tag} | {len(by['int'])} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## clean_answer_words (clean arm)", "", "| adapter | n valid (clean) | mean / median words | clean_answer_s mean / median |", "|---|---|---|---|"]
    for tag in a.tags:
        p = Path(a.root) / tag / "clip_checks.csv"
        if not p.exists():
            L.append(f"| {tag} | (no clip_checks.csv) | | |")
            continue
        rows = [r for r in load(p) if r["arm"] == "clean"]
        L.append(f"| {tag} | {len(rows)} | {fmt(num(rows, 'clean_answer_words'))} | {fmt(num(rows, 'clean_answer_s'))} |")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
