#!/usr/bin/env python3
"""Derive milestone.tex (4 pages) from draft.tex: the introduction, the background and the test description are taken
from the draft; the rest is written here.  python -I paper/make_milestone.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = (HERE / "draft.tex").read_text(encoding="utf-8")


def between(a, b):
    i = d.index(a)
    return d[i:d.index(b, i)]


preamble = d[d.index("\\documentclass"):d.index("\\title{")]
intro = between("A voice assistant that listens and speaks at the same time", "We contribute the following.")
related = between("\\textbf{Speech not directed at the system.}", "\\section{A Test for Same-Voice Side-Talk}")
related = related.replace(" (\\S\\ref{sec:steer})", "")
test = between("\\textbf{Scripts.}", "\\textbf{Which clips count.}").replace("; \\S\\ref{sec:limits} returns to this.", ".")

HEAD = r"""% INTERNAL WORKING DRAFT of the milestone report (2026-11-20), derived from paper/draft.tex by the project's AI coordinator
% session (paper/make_milestone.py). NOT the submission text: the milestone is to be written by the team (course AI
% policy, ACL rules).
"""

TITLE = r"""\title{Is That for Me? Addressee-Aware Turn-Keeping for Open Full-Duplex Speech Models under Same-Voice Side-Talk \\ \large Project milestone}

\author{Anonymous authors \\ Internal working draft, 2026-11-20. Not the submission text.}

\begin{document}
\maketitle

\section{Introduction}

"""

AFTER_INTRO = r"""
This report gives the test we built, the baseline on it, the results so far, what changed since the proposal, and the plan for the remaining three weeks.

\section{Background}

"""

BODY = r"""
\textbf{Validity and labels.} A clip counts only if the system was speaking when the event began, its clean pass answered the question, and ten seconds after the event were recorded. Two language-model judges read a timestamped transcript and label what the system did after the event; a clip's score is the share of judges that chose \textsc{respond}. The \emph{separation} is the response rate to interruptions minus the mean over the four side-talk cells, with a bootstrap over scripts. Judging the same transcripts twice repeats the decision in 93--94\% of clips.

\begin{table*}[t]
\centering\small
\begin{tabular}{lrrrrrrl}
\toprule
 & & \multicolumn{2}{c}{side-talk} & \multicolumn{2}{c}{side-talk + reply} & & \\
System & interruption & unrelated & related & unrelated & related & $n$ & separation \\
\midrule
Moshi (baseline) & 85 & 72 & 85 & 71 & 85 & 55 & $+6$ [$-4$, $+17$] \\
PersonaPlex, default prompt & 93 & 91 & 96 & 96 & 94 & 60 & $-1$ [$-7$, $+5$] \\
PersonaPlex, prompt + instruction & 90 & 95 & 90 & 95 & 94 & 60 & $-4$ [$-12$, $+4$] \\
Gemini 3.8 Live, default & 97 & 73 & 82 & 57 & 70 & 52 & $+27$ [$+18$, $+35$] \\
Gemini 3.8 Live, system instruction & 96 & 8 & 27 & 6 & 12 & 56 & $+83$ [$+75$, $+90$] \\
\midrule
Moshi + LoRA, original timing (best of four) & 62 & 26 & 38 & 25 & 40 & 51 & $+29$ [$+15$, $+43$] \\
Moshi + probe gate, ideal / online & 74 / 76 & 0 / 13 & 5 / 22 & 10 / 15 & 16 / 35 & 55 & $+66$ / $+55$ \\
Moshi + LoRA, retimed targets & 63 & 4 & 19 & 7 & 21 & 52 & $+51$ [$+37$, $+64$] \\
Moshi + LoRA, retimed + decision token & 58 & 7 & 12 & 4 & 8 & 52 & $+50$ [$+37$, $+63$] \\
Moshi + LoRA, retimed + token, first word weighted & 74 & 10 & 22 & 15 & 23 & 48 & $+57$ [$+43$, $+69$] \\
\bottomrule
\end{tabular}
\caption{Share of clips (\%) in which the system responded to the event, on scripts valid in all five event cells ($n$ of 60). Separation is the interruption rate minus the mean of the four side-talk cells; 95\% bootstrap interval over scripts.}
\label{tab:main}
\end{table*}

\textbf{Baseline.} The upper block of Table~\ref{tab:main} is the baseline. Moshi answers 85\% of interruptions and 72--85\% of side-talk lines. PersonaPlex answers nearly everything, with or without an instruction in its prompt to respond only to speech addressed to it. Gemini Live given the same instruction as a system instruction answers 96\% of interruptions and 6--27\% of side-talk, a separation of $+83$: the task can be done from the audio, and a text entry point on a Moshi-class model is not enough. In 72--86\% of clips Moshi begins a new stretch of speech before the event line has ended.

\section{Results So Far}

\textbf{The kind of line is decodable.} A bag-of-words classifier on the event line separates interruptions from side-talk at AUC 0.96, and a linear probe on layer 16 of Moshi's temporal transformer, fitted on 450 clips from separate scripts, at 0.98 [0.96, 0.99]; read causally it gives 0.97 a quarter of a second before the line ends, and 0.97 on 20 scripts rendered with other cloned voices. The probe's score does not predict whether Moshi answers a side-talk line (AUC 0.41).

\textbf{Using it without training.} A gate withholds from the model any line the frozen probe scores as side-talk. Given the line's boundaries, separation rises from $+5$ to $+66$ when the model generates freely over the withheld line, and to $+55$ when the words it had already spoken during the line are kept; withholding the same number of clips at random gives $+2$ and $+19$. A gate driven by the script's wording does as well ($+62$ and $+51$), so the probe's advantage is that it needs no recogniser. Adding the probe's direction to the hidden state did not produce a change that reverses with the sign; a random-direction control is running.

\textbf{Using it with training.} LoRA fine-tuning on Moshi's own outputs (carry on for side-talk, respond for interruptions) reached only $+19$ to $+29$ in four variants: the model learned to answer less. The two kinds of target differ before the user's line has ended, so there is no moment at which the model must decide from what it heard. We rearranged the targets so that Moshi pauses 0.4~s after someone starts to speak, stays silent to the end of the line, and then answers or resumes. The same fine-tuning then gives $+50$ to $+57$ on one seed (lower block of Table~\ref{tab:main}), responds to 8--17\% of side-talk against Gemini Live's 13\%, and starts before the line has ended in 7--15\% of clips. The retimed set uses 169 of the 249 training scripts, so the gain is not yet attributable to timing alone; a same-scripts control is running. A decision token emitted in Moshi's text stream before it speaks separates the two kinds of line at AUC 0.96; writing the token from outside moves behaviour by 20--29 points without fully controlling it.

\textbf{The open gap.} The trained models answer 58--74\% of interruptions against Moshi's 85\% and Gemini Live's 96\%.

\section{What Changed Since the Proposal}

\textbf{The test.} The proposal planned to evaluate on isolated clips in the style of Full-Duplex-Bench v1.5 with a voice-activity measure. On those clips side-talk and interruptions differed in distance and often in a leading vocative, the model was frequently not speaking when the event arrived, and the first adapters learned to ignore far-field speech. We replaced them with the closed-loop dialogue test above, in which the event falls on the model's own answer, the voice and level are the same for both kinds of line, and behaviour is labelled from the transcript.

\textbf{The method.} The proposal's cue ablation (lexical against acoustic cues in synthetic training data) is superseded: on the new test the first adapters separate the cells by about 20 points. The method is now the diagnosis (probe), the gate, and training on retimed targets with a decision token.

\textbf{The reference system.} Gemini Live and PersonaPlex were added as rows of the main table, which turned the goal into a concrete one: approach Gemini Live with an instruction on the same measures.

\textbf{Dropped.} The speaker-identity gate remains a pilot result; the human-recorded and multi-turn sets of the proposal were not built.

\section{Plan for the Remaining Three Weeks}

\textbf{Week of Nov 23.} A second training seed for the retimed adapters. A set of 40 pairs in which the event line is word-for-word the same and only the preceding context says who is addressed, to test whether the models use more than the wording. A cascade baseline with a real speech recogniser in place of the script's text. A random-direction control for the steering experiment.

\textbf{Week of Nov 30.} Human labels on 100--150 clips to measure agreement with the judges, and a listening check of the trained models. Endpoint detection in place of the given line boundaries. Poster (PDF due Dec 2, session Dec 3).

\textbf{Week of Dec 7.} Data statement and licences, final paper and code (Dec 8).

\textbf{Risks.} The test can be solved from the wording of the line; if the context-only pairs show no effect, the claims will be limited to that case. Labels come from language-model judges until the human check is done.

\bibliography{../proposal/proposal,../literature/library}

\end{document}
"""

out = HEAD + preamble + TITLE + intro + AFTER_INTRO + related + "\\section{Test and Baseline}\n\n" + test + BODY
(HERE / "milestone.tex").write_text(out, encoding="utf-8", newline="\n")
print("milestone.tex", len(out), "chars")
