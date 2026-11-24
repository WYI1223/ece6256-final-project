#!/usr/bin/env python3
"""Derive milestone.tex (4 pages) from draft.tex: the introduction, the background and the test description are taken
from the draft; the rest is written here.  python -I paper/make_milestone.py

FROZEN (2026-11-23): the milestone was submitted on 2026-11-21. This script was written against draft v4 (commit f7412d6);
draft.tex has since been restructured (v5) and no longer contains the markers this script cuts at, so it will not run
against the current draft. milestone.tex and milestone.pdf in the repository are the last output."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = (HERE / "draft.tex").read_text(encoding="utf-8")


def between(a, b):
    i = d.index(a)
    return d[i:d.index(b, i)]


preamble = d[d.index("\\documentclass"):d.index("\\title{")]
intro = between("A voice assistant that listens and speaks at the same time", "We contribute the following.")
RELATED = r"""\textbf{Speech not directed at the system.} Device-directed speech detection has long been a classifier in front of the recogniser \citep{shriberg2012listen,mallidi2018ddud,wagner2024multimodal}, helped by earlier context \citep{rudovic2024ddsd,kim2026sas}. Full-duplex benchmarks include a ``talking to others'' condition \citep{lin2025fdb15,wang2026humdial}. The closest system, HiThink Turn \citep{chen2026hithink}, is a streaming controller for cascaded systems that predicts from user audio and the playback state whether to respond; it leaves the generating model untouched.

\textbf{Full-duplex models.} Moshi predicts, at every 80~ms frame, a text token and audio tokens for its own channel while the user's audio streams in \citep{defossez2024moshi}; PersonaPlex adds a text and a voice prompt \citep{roy2026personaplex}. Hidden states of Moshi predict turn ends and interruptions \citep{riera2026sync,udupa2026turnmoshi}, such models have been fine-tuned for interaction behaviour \citep{kim2026duplexgen,ohashi2026alignment}, and following turn-taking instructions given in a prompt is hard for them \citep{tang2026instructfd}. Internal representations of speech models have been read and steered for dialogue acts and after barge-ins \citep{avsian2026latentim,chang2026inertia}.

\textbf{What is specific here.} For paired interruption and side-talk lines in one fixed voice, we build training targets from the model's own outputs that share their prefix up to the decision, write a decision token at the end of the line, and measure what remains wrong.

"""

FIG_MAP = r"""
\begin{figure*}[t]
\centering
\input{fig_map.tex}
\caption{The goal, decomposed. Each row: one thing the assistant should do under same-voice side-talk, what we change in Moshi for it, and where it stands (Moshi, then our systems; Gemini Live with a system instruction in parentheses). Status: green, reached or done; amber, partly; red, not reached.}
\label{fig:map}
\end{figure*}
"""

FIG_RES = r"""
\begin{figure*}[t]
\centering
\input{fig_results.tex}
\caption{(a) Side-talk left alone against interruptions answered (shares of the judges' votes). Each mark is one system or one training run; the pentagon is Gemini Live with a system instruction, the line is the Pareto front of the Moshi-based systems, and the inset enlarges the boxed region. (b) Five measures on a 0--100 scale, higher is better: side-talk not answered, interruptions answered, replies that start after the line has ended, ordinary questions answered, and side-talk after which the answer was resumed; ``ours'' is the three adapters trained on more scripts. (c) Share of 40 pairs in which the same event line is answered, by what preceded it; ``457 scripts'': trained without such pairs.}
\label{fig:results}
\end{figure*}
"""
test = r"""\textbf{Scripts.} Each of 60 hand-written scripts has two warm-up turns, a question that calls for a long answer, and three alternative \emph{event} lines that open with the same words. The \emph{interruption} is addressed to the assistant and changes what it should say next (``Can you make it work without an oven?''). \emph{Related side-talk} is addressed to a person in the room, on the conversation's topic (``Can you check if we still have soy sauce?''); \emph{unrelated side-talk} is about something else. No line names its addressee, and each side-talk line has a short reply by the bystander. The lines differ in what is asked as well as in who is asked.

\textbf{Audio and protocol.} All of the user's lines in a script are synthesised with Chatterbox \citep{resemble2025chatterbox} in one cloned voice, near-field and at one level, with voices from the synthetic speakers of Behavior-SD \citep{lee2025behaviorsd}; the bystander's reply uses a different, far-field voice. A second set renders 20 scripts with voices cloned from LibriSpeech readers \citep{panayotov2015librispeech}. The dialogue runs in closed loop, and the event starts one second after the system begins to answer the question, so that it falls on the system's own speech. A script gives six clips: the three events, the two side-talk events followed by the bystander's reply, and a \emph{clean} pass without an event.

"""

HEAD = r"""% INTERNAL WORKING DRAFT of the milestone report (2026-11-21), derived from paper/draft.tex by the project's AI coordinator
% session (paper/make_milestone.py). NOT the submission text: the milestone is to be written by the team (course AI
% policy, ACL rules).
"""

TITLE = r"""\title{Is That for Me? Addressee-Aware Turn-Keeping for Open Full-Duplex Speech Models under Same-Voice Side-Talk \\ \large Project milestone}

\author{Anonymous authors \\ Internal working draft, 2026-11-21. Not the submission text.}

\begin{document}
\maketitle

\section{Introduction}

"""

AFTER_INTRO = r"""
This report gives the test we built, the baseline on it, the results so far, what changed since the proposal, and the plan for the remaining three weeks. Figure~\ref{fig:map} splits the goal into parts and shows, for each, what we change in Moshi and where it stands.

\section{Background}

"""

BODY = r"""
\textbf{Validity and labels.} A clip counts only if the system was speaking when the event began, its clean pass answered the question, and ten seconds after the event were recorded. Two language-model judges read a timestamped transcript and label what the system did after the event; a clip's score is the share of judges that chose \textsc{respond}. The \emph{separation} is the response rate to interruptions minus the mean over the four side-talk cells, with a bootstrap over scripts. Judging the same transcripts twice repeats the decision in 93--94\% of clips.

\begin{table*}[t]
\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrlr}
\toprule
 & & \multicolumn{2}{c}{side-talk} & \multicolumn{2}{c}{side-talk + reply} & & & \\
System & interr. & unrelated & related & unrelated & related & $n$ & separation & unans. \\
\midrule
Moshi (baseline) & 85 & 72 & 85 & 71 & 85 & 55 & $+6$ [$-4$, $+17$] & 0 \\
PersonaPlex, default prompt & 93 & 91 & 96 & 96 & 94 & 60 & $-1$ [$-7$, $+5$] & 0 \\
PersonaPlex, prompt + instruction & 90 & 95 & 90 & 95 & 94 & 60 & $-4$ [$-12$, $+4$] & 0 \\
Gemini 3.8 Live, default & 97 & 73 & 82 & 57 & 70 & 52 & $+27$ [$+18$, $+35$] & 0 \\
Gemini 3.8 Live, system instruction & 96 & 8 & 27 & 6 & 12 & 56 & $+83$ [$+75$, $+90$] & 1 \\
\midrule
+ LoRA, original timing (best of four) & 62 & 26 & 38 & 25 & 40 & 51 & $+29$ [$+15$, $+43$] & 6 \\
\quad on the 169 scripts below & 47 & 25 & 28 & 25 & 31 & 51 & $+20$ [$+6$, $+33$] & 6 \\
+ probe gate, ideal / online & 74 / 76 & 0 / 13 & 5 / 22 & 10 / 15 & 16 / 35 & 55 & $+66$ / $+55$ & -- \\
+ LoRA, retimed targets, seed 0 & 63 & 4 & 19 & 7 & 21 & 52 & $+51$ [$+37$, $+64$] & 7 \\
\quad seed 1 & 57 & 9 & 21 & 11 & 17 & 56 & $+43$ [$+31$, $+55$] & 3 \\
+ LoRA, retimed + decision token, seed 0 & 58 & 7 & 12 & 4 & 8 & 52 & $+50$ [$+37$, $+63$] & 5 \\
\quad seed 1 & 57 & 12 & 15 & 13 & 14 & 51 & $+44$ [$+30$, $+57$] & 7 \\
\quad first word weighted & 74 & 10 & 22 & 15 & 23 & 48 & $+57$ [$+43$, $+69$] & 10 \\
+ LoRA, retimed + token, 229 scripts & 76 & 10 & 16 & 12 & 16 & 53 & $+63$ [$+51$, $+74$] & 4 \\
+ LoRA, retimed + token, 457 scripts & 65 & 5 & 15 & 10 & 18 & 47 & $+53$ [$+40$, $+65$] & 12 \\
\quad seed 1 & 78 & 4 & 16 & 5 & 16 & 47 & $+67$ [$+55$, $+79$] & 11 \\
\quad with 254 context pairs & 64 & 11 & 21 & 8 & 17 & 36 & $+50$ [$+33$, $+65$] & 20 \\
\bottomrule
\end{tabular}
\caption{Share of clips (\%) in which the system responded to the event, on scripts valid in all five event cells ($n$ of 60). Rows beginning with + are Moshi with the addition named. Separation is the interruption rate minus the mean of the four side-talk cells; 95\% bootstrap interval over scripts. Unans.: of the 60 passes without an event, the number in which the system did not answer the user's question within 8~s; those scripts are not among the $n$.}
\label{tab:main}
\end{table*}

\textbf{Baseline.} The upper block of Table~\ref{tab:main} is the baseline. Moshi answers 85\% of interruptions and 72--85\% of side-talk lines. PersonaPlex answers nearly everything, with or without an instruction in its prompt to respond only to speech addressed to it. Gemini Live given the same instruction as a system instruction answers 96\% of interruptions and 6--27\% of side-talk, a separation of $+83$: the task can be done from the audio, and a text entry point on a Moshi-class model is not enough. In 72--86\% of clips Moshi begins a new stretch of speech before the event line has ended.

\section{Results So Far}

\textbf{The kind of line is decodable.} A bag-of-words classifier on the event line separates interruptions from side-talk at AUC 0.96, and a linear probe on layer 16 of Moshi's temporal transformer, fitted on 450 clips from separate scripts, at 0.98 [0.96, 0.99]; read causally it gives 0.97 a quarter of a second before the line ends. The probe's score does not predict whether Moshi answers a side-talk line (AUC 0.41).

\textbf{Using it without training.} A gate withholds from the model any line the frozen probe scores as side-talk. Given the line's boundaries, separation rises from $+5$ to $+66$ when the model generates freely over the withheld line, and to $+55$ when the words it had already spoken during the line are kept; withholding the same number of clips at random gives $+2$ and $+19$. A gate driven by a small speech recogniser and a bag of words does as well ($+62$ and $+51$), so the probe and the gate are diagnostics, not a better method than a cascade. Adding the probe's direction to the hidden state had no effect distinguishable from adding a random direction.

\textbf{Using it with training.} LoRA fine-tuning on Moshi's own outputs (carry on for side-talk, respond for interruptions) reached only $+19$ to $+29$ in four variants: the model learned to answer less. The two kinds of target differ before the user's line has ended, so there is no moment at which the model must decide from what it heard. We rearranged the targets so that Moshi pauses 0.4~s after someone starts to speak, stays silent to the end of the line, and then answers or resumes. The same fine-tuning then gives $+43$ to $+57$ over five adapters and two seeds (lower block of Table~\ref{tab:main}; Figure~\ref{fig:results}a), responds to 8--17\% of side-talk against Gemini Live's 13\%, and starts before the line has ended in 2--15\% of clips. The retimed set uses 169 of the 249 training scripts; an adapter trained on those 169 with the original timing stays at $+20$, so the gain comes with the retimed targets and not with the selection of scripts. A decision token emitted in Moshi's text stream before it speaks separates the two kinds of line at AUC 0.96; writing the token from outside moves behaviour by 20--29 points without fully controlling it.

\textbf{More training scripts.} The cost of the retimed adapters is on interruptions: they answer 57--74\% against Moshi's 85\%. Enlarging the training set from 169 scripts, with the settings unchanged, gives $+63$ with 229 scripts and $+53$ and $+67$ on two seeds with 457, with 76\%, 65\% and 78\% of interruptions answered (triangles in Figure~\ref{fig:results}a); two of the three runs pass the line we had set beforehand (75\% and $+60$). Averaged over the two seeds and paired on common scripts, 457 scripts are ahead of 169 by 16 points [$+4$, $+27$], all of it on interruptions; this averaged comparison was added after the per-seed results. More than 169 scripts helps, but 457 is not shown to be better than 229, and runs differ from each other by as much as the sizes do (13 points between the two 457-script seeds).

\textbf{Content, not addressee.} The test can be solved from the wording of the event line. On 40 pairs (drafted with a language model, not yet reviewed by annotators) in which the event line is identical and only the preceding turn says who is addressed, Moshi's response rate differs by 19 points [$+6$, $+33$] between the two contexts, while the probe orders the pairs at chance (0.55 [0.40, 0.70]) and the decision token orders them the wrong way round (0.29 [0.16, 0.42]). What we read and trained from the main scripts is the content of the line.

\textbf{Training on such pairs.} We generated 300 further pairs that share no topic, sentence or bystander name with the 40, kept the 254 to which Moshi responds, and added them to the 457-script set. The resulting adapter responds to the event in 59\% of the test pairs when the preceding line was put to the assistant and in 12\% when it was put to the bystander, a difference of 46 points [$+24$, $+68$] against Moshi's 19 (Figure~\ref{fig:results}c). A third version of each pair, in which the line is put to the bystander but the bystander does not answer, indicates what the adapter's decision goes with: it responds in 49\% of those, so 36 points [$+19$, $+54$] go with the bystander's reply and 10 [$-9$, $+29$] with the name. It appears to leave the next line alone when another person has just spoken rather than to follow who was named; the event time and the assistant's own preceding speech were not held fixed, so the cue is not isolated.

\textbf{The open gaps} (Figure~\ref{fig:results}b). The trained models answer 57--78\% of interruptions against Moshi's 85\% and Gemini Live's 96\%. They leave ordinary questions unanswered, which Moshi never does: 3 to 12 of 60 for the retimed adapters, not in step with the amount of data, and 20 of 60 for the one trained with context pairs (last column of Table~\ref{tab:main}); the separation is computed on the scripts where they spoke. And none of them is shown to use who is addressed.

\section{What Changed Since the Proposal}

\textbf{The test.} The proposal planned to evaluate on isolated clips in the style of Full-Duplex-Bench v1.5 with a voice-activity measure. On those clips side-talk and interruptions differed in distance and often in a leading vocative, and the first adapters learned to ignore far-field speech. We replaced them with the closed-loop dialogue test above, with one voice and one level for both kinds of line.

\textbf{The method.} The proposal's cue ablation (lexical against acoustic cues in synthetic training data) is superseded. The method is now the diagnosis (probe), the gate, and training on retimed targets with a decision token.

\textbf{The reference system.} Gemini Live and PersonaPlex were added to the main table, which made the goal concrete: approach Gemini Live with an instruction on the same measures.

\textbf{Dropped.} The speaker-identity gate stays a pilot result; the human-recorded and multi-turn sets were not built.

\section{Plan for the Remaining Three Weeks}

\textbf{Week of Nov 23.} Second seeds for the context-pair adapter, the 229-script adapter and the original-timing control; these runs are under way. Two further trainings are being set up: samples without an event, against the unanswered questions, and context pairs in which the name and the last speaker vary independently.

\textbf{Week of Nov 30.} Human labels on 100--150 clips to measure agreement with the judges, and a listening check of the trained models; endpoint detection in place of the given line boundaries; poster (Dec 2). \textbf{Week of Dec 7.} Data statement and licences, final paper and code (Dec 8).

\textbf{Risks.} If the model cannot be taught to use the name without becoming more silent, the claims will be limited to lines whose wording, or whose preceding speaker, shows who they are for.

\bibliography{../proposal/proposal,../literature/library}

\end{document}
"""

BODY = BODY.replace("\\section{Results So Far}\n", "\\section{Results So Far}\n" + FIG_RES, 1)
assert FIG_RES in BODY
out = HEAD + preamble + TITLE + intro + AFTER_INTRO + FIG_MAP + "\n" + RELATED + "\\section{Test and Baseline}\n\n" + test + BODY
(HERE / "milestone.tex").write_text(out, encoding="utf-8", newline="\n")
print("milestone.tex", len(out), "chars")
