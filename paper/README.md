# paper/

`draft.tex` is an **internal working draft** (2026-11-20). It was written by the project's AI coordinator session from the
results in `design/` and `pace/results/` so that the review rounds have a manuscript to read. It is not the submission
text. The course follows the ACL policy on generative assistance: the submitted milestone and paper are to be written by
the team, with every number re-checked, every citation read by a team member, and the AI-use disclosure in the
Acknowledgements written by the authors.

Build (TeX Live): `pdflatex draft && bibtex draft && pdflatex draft && pdflatex draft`. The bibliography reads
`../proposal/proposal.bib` and `../literature/library.bib`; `acl.sty` and `acl_natbib.bst` are copied from `proposal/`.

Where the numbers come from: `design/dialogue_test.md`, sections 11-22; tables under `pace/results/dialogue/`.
