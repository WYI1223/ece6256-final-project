# Milestone submission folder (11/21 23:59, Gradescope)

Upload this folder to Overleaf as is (main.tex, acl.sty, acl_natbib.bst, proposal.bib, library.bib) and compile with pdfLaTeX + BibTeX.

`main.tex` = `../milestone.tex` (the coordinator's internal draft) with only these mechanical changes:

- `[review]` → `[final]`; real author block (from `proposal/proposal.tex`); the "internal draft" header comment removed
- Table 1: row "same, seed 1" for the original-timing control (P17), computed with `make_tables.py`'s method (5-cell population, seed 42, 10,000 draws)
- empty `\section*{Acknowledgements}` for the AI-use disclosure
- bibliography paths made local
- the control's two seeds in "Using it with training" (paired differences with make_tables' method) and the state of the second seeds in the plan (11/21)

Checked (11/21): `make_tables.py` rerun from the label files reproduces `../tables.md` byte for byte; every row of Table 1 matches `tables.md` (probe gate row: `design/dialogue_test.md` 18); all 33 citation keys resolve.

Still to do by the team (course policy: the text is written by the authors):

1. Write / rewrite the prose (it is still the AI draft's wording).
2. Write the AI-use disclosure under Acknowledgements.
3. Update the plan line once P18 (229 scripts, seed 1) is judged.
4. Compile and confirm the body ends within 4 pages (the draft ended mid-column on p. 4; the author block, one table row and the Acknowledgements heading were added).
5. Read every cited paper you keep (paper/README.md).
