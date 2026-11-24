#!/usr/bin/env python3
"""Figures for the milestone and the draft, as TikZ / pgfplots source with the numbers filled in from the label files
(the same loaders as make_tables.py):

  fig_map.tex      the decomposition map: the goal, its parts, what is changed in Moshi for each, where each stands
  fig_results.tex  (a) the trade-off between leaving side-talk alone and answering interruptions, with the Pareto front
                   of the Moshi-based systems; (b) a five-axis profile of Moshi, Gemini Live and our adapters;
                   (c) the context pairs

python -I paper/make_figures.py        (then compile milestone.tex / draft.tex, which \\input the two files)

Numbers that this script does not compute are marked HARD-CODED with their source."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_tables as mt  # noqa: E402

D = mt.D
CHK = {name: D / chk for name, lab, chk in mt.SYSTEMS}
S = {name: mt.load(D / lab, D / chk) for name, lab, chk in mt.SYSTEMS}


def vote_share(s, arms, label="RESPOND"):
    v = [l == label for a in arms for n in s["ns5"] for l, _ in s["votes"][(a, n)]]
    return 100 * sum(v) / len(v)


def sep(s):
    return 100 * float(np.mean(mt.sep_vals(s, s["ns5"])))


def early(checks):
    """Share (%) of valid event clips, among those with a timed next stretch of speech, in which it began before the line's end."""
    rows = [r for r in csv.DictReader(open(checks, encoding="utf-8")) if r["arm"] != "clean" and r["valid"] == "1" and r.get("new_stretch_rel_end_s") not in ("", None)]
    return 100 * sum(float(r["new_stretch_rel_end_s"]) < 0 for r in rows) / len(rows)


INT = {k: vote_share(v, ["int"]) for k, v in S.items()}           # interruptions answered
STK = {k: vote_share(v, mt.ST) for k, v in S.items()}            # side-talk answered
CONT = {k: vote_share(v, mt.ST, "CONTINUE") for k, v in S.items()}  # carried on after side-talk
ANSW = {k: 100 * (1 - v["noans"][0] / v["noans"][1]) for k, v in S.items()}  # ordinary questions answered

MOSHI, GEM, GEMD, PP = "Moshi", "Gemini 3.8 Live, system instruction", "Gemini 3.8 Live, default", "PersonaPlex, default prompt"
ORIG = [k for k in S if k.startswith("LoRA orig. timing")]
RET169 = ["LoRA retimed", "LoRA retimed, seed 1", "LoRA retimed + token", "LoRA retimed + token, seed 1", "LoRA retimed + token, first word weighted"]
MORE = ["LoRA retimed + token, 229 scripts", "LoRA retimed + token, 457 scripts", "LoRA retimed + token, 457 scripts, seed 1"]
CTX = "LoRA retimed + token + context pairs, 457 scripts"
CTX2 = "LoRA retimed + token + context pairs v2, 457 scripts"
CLEAN = "LoRA retimed + token + no-event samples, 457 scripts"
SFT2 = "LoRA retimed + token, 457 scripts, + 1000 SFT steps"
DPO = "LoRA retimed + token, 457 scripts, + 1000 DPO steps"
RETALL = RET169 + MORE + [CTX, CTX2, CLEAN, SFT2, DPO]
assert all(k in S for k in ORIG + RETALL)

# The unsteered Moshi run of the gate experiment is the same model, seed and inputs as the Moshi row, checked with the later version of the checks.
EARLY = {MOSHI: early(D / "gate_v1/full/gateA/clip_checks.csv")}
EARLY.update({k: early(CHK[k]) for k in RETALL})
# HARD-CODED: Gemini Live with the system instruction starts no new stretch before the line's end (design/dialogue_test.md 20.5, scoreboard row 4).
EARLY[GEM] = 0.0
# HARD-CODED: the gate's two rows of Table 2 of the draft (paper/tables.md, probe rule), 55 scripts: (interruptions, side-talk) answered.
GATE = {"ideal": (74, 8), "online": (76, 21)}
# Moshi and Gemini: HARD-CODED ranges over the five event cells (design 20.4, 20.5); ours: computed per cell over the adapters.
def early_cells(checks):
    rows = [r for r in csv.DictReader(open(checks, encoding="utf-8")) if r["arm"] != "clean" and r["valid"] == "1" and r.get("new_stretch_rel_end_s") not in ("", None)]
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(float(r["new_stretch_rel_end_s"]) < 0)
    return [100 * sum(v) / len(v) for v in by.values()]


_ec = [x for k in RETALL for x in early_cells(CHK[k])]
EARLY_TXT = ("72--86\\%", f"{round(min(_ec))}--{round(max(_ec))}\\%", "0--4\\%")

r1 = lambda x: int(float(f"{x:.1f}") + 0.5)   # one decimal first, then half up, as the tables of the draft were rounded
rng = lambda xs: (r1(min(xs)), r1(max(xs)))
st_lo, st_hi = rng([STK[k] for k in RETALL])
in_lo, in_hi = rng([INT[k] for k in RETALL])
sp_lo, sp_hi = rng([sep(S[k]) for k in RETALL])
un_lo, un_hi = rng([S[k]["noans"][0] for k in RETALL])

# ---- context pairs (same loader as make_tables.py)
AMB = D / "ambiguity_v0" / "labels"


def amb(*dirs):
    v = defaultdict(list)
    for d in dirs:
        for f in sorted((AMB / d).glob("behavior.*.csv")):
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("label"):
                    v[(r["arm"], r["n"])].append(r["label"] == "RESPOND")
    return v


PN = [str(i) for i in range(1, 41)]
arm = lambda v, a: 100 * float(np.mean([np.mean(v[(a, n)]) for n in PN])) if all((a, n) in v for n in PN) else None
CP = {"Moshi": amb("base", "noreply_base"), "LoRA, 457 scripts": amb("listen_tag_nall_s0"), "+ context pairs": amb("ctx_nall_s0", "noreply_ctx_nall_s0"),
      "+ pairs, cues separated": amb("ctx2_nall_s0", "noreply_ctx2_nall_s0")}
CPR = {k: [arm(v, a) for a in ("ctx_me", "ctx_other", "ctx_other_noreply")] for k, v in CP.items()}
gapA_B = lambda k: r1(CPR[k][0] - CPR[k][1])
nameAC = r1(CPR["+ pairs, cues separated"][0] - CPR["+ pairs, cues separated"][2])

PRE = r"""% Generated by paper/make_figures.py from the label files; do not edit by hand.
\definecolor{vBlue}{HTML}{2A78D6}\definecolor{vOrange}{HTML}{EB6834}\definecolor{vAqua}{HTML}{1BAF7A}
\definecolor{vInk}{HTML}{0B0B0B}\definecolor{vMute}{HTML}{52514E}\definecolor{vGrid}{HTML}{E1E0D9}\definecolor{vAxis}{HTML}{C3C2B7}\definecolor{vFill}{HTML}{F4F3EF}
\definecolor{vGood}{HTML}{0CA30C}\definecolor{vWarn}{HTML}{FAB219}\definecolor{vCrit}{HTML}{D03B3B}
\providecommand{\vfN}{\sffamily\fontsize{6.6}{7.6}\selectfont}\providecommand{\vfS}{\sffamily\fontsize{5.6}{6.6}\selectfont}\providecommand{\vfB}{\sffamily\bfseries\fontsize{7}{8}\selectfont}
"""

# =====================================================================================================================
# Figure 1: decomposition map
# =====================================================================================================================
ROWS = [  # (what the assistant should do, where in Moshi, what we change, result, status colour, status word)
    ("Know which kind of line it is hearing", "hidden state", "probe at layer 16; input gate, no training",
     r"AUC 0.98; separation +5 $\rightarrow$ +55 / +66", "good", "diagnostic"),
    ("Leave lines meant for others alone", "training targets", "retimed targets: stop, listen, then decide",
     rf"side-talk answered: {STK[MOSHI]:.0f}\% $\rightarrow$ {st_lo}--{st_hi}\% ({STK[GEM]:.0f}\%)", "good", "reached"),
    ("Wait until the speaker has finished", "training targets", "same targets: the reply starts after the line",
     rf"early starts: {EARLY_TXT[0]} $\rightarrow$ {EARLY_TXT[1]} ({EARLY_TXT[2]})", "warn", "close"),
    ("Show its decision", "text stream", r"a ``for me / not for me'' token before it speaks",
     r"AUC 0.96; forcing it moves answers by 20--29 pts", "good", "done"),
    ("Still answer lines meant for it", "loss", "more scripts; a preference stage (DPO)",
     rf"interruptions answered: {INT[MOSHI]:.0f}\% $\rightarrow$ {in_lo}--{in_hi}\% ({INT[GEM]:.0f}\%)", "warn", "partial"),
    ("Keep answering ordinary questions", "training data", "samples without an event; silence as a rejected reply",
     rf"unanswered, of 60: 0 $\rightarrow$ {un_lo}--{un_hi} (1)", "crit", "open"),
    ("Go by who is addressed, not by wording", "training data", "pairs with the same line; name and speaker separated",
     rf"A over B: {gapA_B('Moshi')} $\rightarrow$ {gapA_B('+ pairs, cues separated')}--{gapA_B('+ context pairs')} pts; the name alone: +{nameAC} pts", "warn", "partial"),
]
RH, GAP = 0.58, 0.07
xa, wa = 2.9, 3.1        # sub-goal card (text width)
xt = 6.36                # where in Moshi (tag)
xb, wb = 7.82, 3.15      # what we change
xc, wc = 11.1, 3.3       # result
xs, ws = 14.55, 1.02     # status pill
top = (RH + GAP) * len(ROWS)
L = [PRE, r"\begin{tikzpicture}[x=1cm,y=1cm,font=\vfN,every node/.style={inner sep=1.5pt},execute at begin node=\hyphenpenalty10000\exhyphenpenalty10000\relax]"]
hdr = top + 0.17
for x, t in ((xa + 0.05, "What the assistant should do"), (xt, "Where"), (xb, "What we change in Moshi"), (xc, r"Moshi $\rightarrow$ ours (Gemini Live)"), (xs, "Status")):
    L.append(rf"\node[anchor=west,font=\vfS\bfseries,text=vMute] at ({x:.2f},{hdr:.2f}) {{{t}}};")
gy = top / 2 - GAP / 2
L.append(rf"\node[fill=vInk,rounded corners=3pt,text=white,text width=2.0cm,align=center,inner sep=5pt,font=\vfN] (goal) at (1.2,{gy:.2f}) "
         rf"{{{{\vfB GOAL}}\\[2pt] Moshi keeps its turn under same-voice side-talk, as Gemini Live does\\[5pt] {{\vfS separation}}\\ {{\vfB +{sep(S[MOSHI]):.0f} $\rightarrow$ +{sp_lo} to +{sp_hi}}}\\ {{\vfS Gemini Live +{sep(S[GEM]):.0f}}}}};")
COL = {"good": ("vGood", "white"), "warn": ("vWarn", "vInk"), "crit": ("vCrit", "white")}
for i, (a, where, b, c, st, word) in enumerate(ROWS):
    y = top - (RH + GAP) * i - RH / 2 - GAP / 2
    L.append(rf"\draw[vAxis,line width=0.6pt] (goal.east) .. controls +(0.4,0) and +(-0.4,0) .. ({xa - 0.02:.2f},{y:.2f});")
    L.append(rf"\node[anchor=west,fill=vFill,rounded corners=2pt,minimum height={RH}cm,text width={wa}cm,align=left,inner xsep=4pt,font=\vfN\bfseries,text=vInk] at ({xa:.2f},{y:.2f}) {{{a}}};")
    L.append(rf"\node[anchor=west,draw=vAxis,line width=0.4pt,rounded corners=2pt,text=vMute,inner xsep=2.5pt,inner ysep=2pt,font=\vfS] at ({xt:.2f},{y:.2f}) {{{where}}};")
    L.append(rf"\node[anchor=west,text width={wb}cm,align=left,text=vInk] at ({xb:.2f},{y:.2f}) {{{b}}};")
    L.append(rf"\node[anchor=west,text width={wc}cm,align=left,text=vInk] at ({xc:.2f},{y:.2f}) {{{c}}};")
    fill, ink = COL[st]
    L.append(rf"\node[anchor=west,fill={fill},rounded corners=3.5pt,text={ink},minimum width={ws}cm,minimum height=0.3cm,inner xsep=2pt,inner ysep=1.5pt,font=\vfS\bfseries] at ({xs:.2f},{y:.2f}) {{{word}}};")
L.append(r"\end{tikzpicture}")
(HERE / "fig_map.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")

# =====================================================================================================================
# Figure 2
# =====================================================================================================================
AX = (r"axis lines=left,width=%s,height=%s,scale only axis,axis line style={-,vAxis,line width=0.5pt},tick style={vAxis,line width=0.5pt},"
      r"tick label style={font=\vfS,text=vMute},label style={font=\vfN,text=vInk},xlabel shift=-2pt,ylabel shift=-3pt,"
      r"grid=major,major grid style={vGrid,line width=0.3pt},clip=false")
TITLE = r"\node[anchor=south west,font=\vfB,text=vInk,inner sep=0pt] at (%s) {%s};"
H = "3.55cm"
F = [PRE, r"\begin{tikzpicture}[font=\vfN]"]

# ---- (a) trade-off and Pareto front: x = side-talk left alone, y = interruptions answered
pt = lambda k: (100 - STK[k], INT[k])
P = {k: pt(k) for k in [MOSHI] + ORIG + RETALL}
FIRST = [k for k in RET169 + MORE + [CTX, CTX2, CLEAN]]
P["gate, ideal"] = (100 - GATE["ideal"][1], GATE["ideal"][0])
P["gate, online"] = (100 - GATE["online"][1], GATE["online"][0])
front = sorted([k for k, (x, y) in P.items() if not any((x2 >= x and y2 >= y and (x2 > x or y2 > y)) for k2, (x2, y2) in P.items() if k2 != k)], key=lambda k: P[k][0])
cs = lambda ks: " ".join(f"({P[k][0]:.1f},{P[k][1]:.1f})" if k in P else f"({pt(k)[0]:.1f},{pt(k)[1]:.1f})" for k in ks)
YMIN = 30


def stairs(ks, x0=None, y1=None):
    """The front as a staircase: from each point down to the next point's level, then right to it; ends at the lower edge."""
    p = [f"(axis cs:{P[ks[0]][0]:.1f},{P[ks[0]][1]:.1f})"] if x0 is None else [f"(axis cs:{x0},{y1:.1f})", f"(axis cs:{P[ks[0]][0]:.1f},{y1:.1f})", f"(axis cs:{P[ks[0]][0]:.1f},{P[ks[0]][1]:.1f})"]
    for a, b in zip(ks, ks[1:]):
        p += [f"(axis cs:{P[a][0]:.1f},{P[b][1]:.1f})", f"(axis cs:{P[b][0]:.1f},{P[b][1]:.1f})"]
    return p


MARKS = [rf"\addplot[only marks,mark=square*,mark size=1.6pt,vOrange,draw=white,line width=0.3pt] coordinates {{{cs(ORIG)}}};",
         rf"\addplot[only marks,mark=*,mark size=1.8pt,vBlue,draw=white,line width=0.3pt] coordinates {{{cs(RET169)}}};",
         rf"\addplot[only marks,mark=triangle*,mark size=2.5pt,vBlue,draw=white,line width=0.3pt] coordinates {{{cs(MORE + [CTX, CTX2, CLEAN])}}};",
         rf"\addplot[only marks,mark=star,mark size=3.2pt,vBlue,line width=0.9pt] coordinates {{{cs([SFT2, DPO])}}};",
         rf"\addplot[only marks,mark=diamond*,mark size=2.3pt,vAqua,draw=white,line width=0.3pt] coordinates {{{cs(['gate, ideal', 'gate, online'])}}};"]
F.append(r"\begin{axis}[name=A," + AX % ("4.6cm", H) + rf",xmin=0,xmax=100,ymin={YMIN},ymax=102,xtick={{0,25,50,75,100}},ytick={{40,60,80,100}},"
         r"xlabel={side-talk left alone (\%)},ylabel={interruptions answered (\%)}]")
F.append(r"\draw[vInk,line width=0.7pt,line join=round] " + " -- ".join(stairs(front, 0, P[front[0]][1]) + [f"(axis cs:{P[front[-1]][0]:.1f},{YMIN})"]) + ";")
F += MARKS
F.append(rf"\addplot[only marks,mark=*,mark size=2pt,vMute] coordinates {{{cs([MOSHI, PP, GEMD])}}};")
F.append(rf"\addplot[only marks,mark=pentagon*,mark size=3pt,vInk] coordinates {{{cs([GEM])}}};")
for k, lab, anc, dx, dy in [(MOSHI, "Moshi", "north", 0, -3), (PP, "PersonaPlex", "west", 4, 0), (GEMD, "Gemini Live", "west", 4, 0), (GEM, r"+ instruction", "east", -5, 0)]:
    F.append(rf"\node[anchor={anc},inner sep=1pt,text=vInk,align=right,font=\vfS] at ([xshift={dx}pt,yshift={dy}pt]axis cs:{pt(k)[0]:.1f},{pt(k)[1]:.1f}) {{{lab}}};")
F.append(rf"\node[anchor=north,inner sep=2pt,text=vInk,font=\vfS] at (axis cs:52,{P[front[0]][1]:.1f}) {{Pareto front (Moshi-based)}};")
F.append(r"\draw[vMute,line width=0.4pt] (axis cs:78,53) rectangle (axis cs:96,90);")
F.append(r"\end{axis}")
F.append(r"\begin{axis}[name=Z,at={(A.south west)},anchor=south west,xshift=0.38cm,yshift=0.32cm," + AX % ("2.05cm", "1.75cm") +
         r",clip=true,xmin=78,xmax=96,ymin=53,ymax=90,xtick={80,90},ytick={60,70,80},axis background/.style={fill=white},axis lines=box,"
         r"axis line style={-,vMute,line width=0.4pt},tick label style={font=\vfS,text=vMute,inner sep=1pt}]")
zf = [k for k in front if 78 <= P[k][0] <= 96]
F.append(r"\draw[vInk,line width=0.7pt,line join=round] " + " -- ".join(stairs(zf, 78, P[zf[0]][1]) + [f"(axis cs:{P[zf[-1]][0]:.1f},53)"]) + ";")
F += MARKS
F.append(r"\end{axis}")
F.append(r"\draw[vMute,line width=0.3pt] (Z.north east) -- (A.south west |- 0,0) ;" if False else "")
F.append(TITLE % ("$(A.north west)+(-0.75cm,7pt)$", "(a) Trade-off, with the Pareto front"))
sq = r"\tikz\fill[vOrange] (0,0) rectangle (3.4pt,3.4pt);"
ci = r"\tikz\fill[vBlue] (0,0) circle (1.8pt);"
tr = r"\tikz\fill[vBlue] (0,0) -- (4.2pt,0) -- (2.1pt,3.8pt) -- cycle;"
di = r"\tikz\fill[vAqua] (1.9pt,0) -- (3.8pt,2.3pt) -- (1.9pt,4.6pt) -- (0,2.3pt) -- cycle;"
F.append(r"\node[anchor=north west,inner sep=0pt,font=\vfS,text=vInk,align=left] at ($(A.south west)+(-0.75cm,-0.88cm)$) {"
         + rf"LoRA on Moshi: {sq}\,original timing \;{ci}\,retimed, 169 scripts\\[1pt] {tr}\,retimed, more data \;\textcolor{{vBlue}}{{$\ast$}}\,second stage \;{di}\,probe gate" + "};")

# ---- (b) five-axis profile
AXES = [("ignores\\\\side-talk", lambda k: 100 - STK[k]), ("answers\\\\interruptions", lambda k: INT[k]), ("waits for the\\\\line to end", lambda k: 100 - EARLY[k]),
        ("answers ordinary\\\\questions", lambda k: ANSW[k]), ("resumes after\\\\side-talk", lambda k: CONT[k])]
ANG = [90 - 72 * i for i in range(5)]
RAD = 1.5
prof = lambda k: [f(k) for _, f in AXES]
ours = np.array([prof(k) for k in MORE])
omin, omax, omean = ours.min(0), ours.max(0), ours.mean(0)
poly = lambda vals: " -- ".join(f"({a}:{RAD * v / 100:.3f})" for a, v in zip(ANG, vals)) + " -- cycle"
F.append(r"\begin{scope}[shift={($(A.east)+(2.62cm,-0.2cm)$)}]")
for ring in (25, 50, 75, 100):
    F.append(r"\draw[%s,line width=%s] %s;" % ("vAxis" if ring == 100 else "vGrid", "0.5pt" if ring == 100 else "0.3pt", poly([ring] * 5)))
for a in ANG:
    F.append(rf"\draw[vGrid,line width=0.3pt] (0,0) -- ({a}:{RAD});")
F.append(rf"\node[font=\vfS,text=vMute,anchor=north west,inner sep=0.8pt] at (90:{RAD * 0.5:.3f}) {{50}};")
F.append(rf"\fill[vMute,fill opacity=0.14] {poly(prof(MOSHI))}; \draw[vMute,line width=0.8pt,line join=round] {poly(prof(MOSHI))};")
F.append(rf"\fill[vBlue,fill opacity=0.30,even odd rule] {poly(omax)} {poly(omin)};")
F.append(rf"\draw[vBlue,line width=1.1pt,line join=round] {poly(prof(DPO))};")
F.append(rf"\draw[vInk,line width=0.8pt,dash pattern=on 2.5pt off 1.5pt,line join=round] {poly(prof(GEM))};")
ANC = ["south", "west", "north west", "north east", "east"]
for (lab, _), a, anc in zip(AXES, ANG, ANC):
    F.append(rf"\node[anchor={anc},align=center,font=\vfS,text=vInk,inner sep=1.5pt] at ({a}:{RAD + 0.04:.2f}) {{{lab}}};")
F.append(r"\end{scope}")
F.append(TITLE % ("$(A.north east)+(0.55cm,7pt)$", "(b) Profile on five measures"))
F.append(r"\node[anchor=north west,inner sep=0pt,font=\vfS,text=vInk,align=left] at ($(A.south east)+(0.5cm,-0.88cm)$) {"
         r"\tikz[baseline=-0.5ex]\draw[vMute,line width=0.8pt] (0,0) -- (8pt,0);\,Moshi \;"
         r"\tikz[baseline=-0.5ex]\draw[vInk,line width=0.8pt,dash pattern=on 2.5pt off 1.5pt] (0,0) -- (8pt,0);\,Gemini Live + instruction\\[1pt] "
         r"\tikz[baseline=-0.5ex]\draw[vBlue,line width=1.1pt] (0,0) -- (8pt,0);\,ours, with the preference stage\\[1pt] \phantom{\rule{8pt}{1pt}}\,(band: first stage, 3 runs)};")

# ---- (c) context pairs as a dot plot, values listed at the right
F.append(r"\begin{axis}[name=C,at={($(A.east)+(6.35cm,0)$)},anchor=west," + AX % ("2.3cm", H) +
         r",xmin=0,xmax=100,ymin=0.35,ymax=4.75,xtick={0,50,100},ytick={1,2,3,4},yticklabels={{+ pairs, cues\\separated},{+ context\\pairs},{457\\scripts},Moshi},"
         r"ytick style={draw=none},y tick label style={font=\vfS,text=vInk,align=right},ymajorgrids=false,xlabel={event line answered (\%)},y axis line style={draw=none}]")
SH = [("vBlue", "*", "1.8pt", "A"), ("vOrange", "square*", "1.6pt", "B"), ("vAqua", "diamond*", "2.3pt", "C")]
for j, (col, mk, ms, lab) in enumerate(SH):
    F.append(rf"\node[anchor=south,font=\vfS\bfseries,text={col}!85!black,inner sep=1pt] at (axis cs:{112 + 13.5 * j},4.42) {{{lab}}};")
for row, k in zip((4, 3, 2, 1), CPR):
    vals = [v for v in CPR[k] if v is not None]
    F.append(rf"\draw[vAxis,line width=1.4pt,line cap=round] (axis cs:{min(vals):.0f},{row}) -- (axis cs:{max(vals):.0f},{row});")
    for j, ((col, mk, ms, lab), v) in enumerate(zip(SH, CPR[k])):
        F.append(rf"\node[font=\vfS,text=vInk,inner sep=1pt] at (axis cs:{112 + 13.5 * j},{row}) {{{'--' if v is None else f'{v:.0f}'}}};")
        if v is not None:
            F.append(rf"\addplot[only marks,mark={mk},mark size={ms},{col},draw=white,line width=0.3pt] coordinates {{({v:.0f},{row})}};")
F.append(r"\end{axis}")
F.append(TITLE % ("$(C.north west)+(-1.25cm,7pt)$", "(c) Same line, different context"))
F.append(r"\node[anchor=north west,inner sep=0pt,font=\vfS,text=vInk,align=left] at ($(C.south west)+(-1.25cm,-0.88cm)$) {preceding line put to: A the assistant;\\[1pt] B the bystander, who answers; C who does not};")
F.append(r"\end{tikzpicture}")
(HERE / "fig_results.tex").write_text("\n".join(x for x in F if x) + "\n", encoding="utf-8", newline="\n")

print("fig_map.tex, fig_results.tex")
print("side-talk answered, retimed adapters:", st_lo, st_hi, "| interruptions:", in_lo, in_hi, "| separation:", sp_lo, sp_hi, "| unanswered:", un_lo, un_hi)
print("Pareto front (side-talk left alone, interruptions answered):", [(k, round(P[k][0], 1), round(P[k][1], 1)) for k in front])
print("profile axes:", [a.replace("\\\\", " ") for a, _ in AXES])
for k in [MOSHI, GEM] + MORE:
    print(f"  {k:45s}", [round(v) for v in prof(k)])
print("  ours: min", [round(v) for v in omin], "mean", [round(v) for v in omean], "max", [round(v) for v in omax])
print("context pairs A / B / C:", {k: [None if x is None else round(x) for x in v] for k, v in CPR.items()})
