# ECE 6256 Final Project (Fall 2026)

**Working title:** *Is That for Me? Addressee-Aware Turn-Keeping for Open Full-Duplex Speech Models under Same-Voice Side-Talk*

Georgia Tech ECE 6256 Conversational AI, final-project repository (private). Open full-duplex speech models (Moshi, PersonaPlex, Freeze-Omni) answer when the user turns to a third person; the shipped fixes have no published method, and the open remedies gate on speaker identity, which cannot help when the side-talk is in the user's own voice. We measure how much identity gating solves, build a de-shortcut same-voice side-talk test set with voice cloning, LoRA-fine-tune Moshi on cue-controlled synthetic side-talk, and ablate lexical against acoustic cues.

**Status (2026-11-12):** proposal submitted 11/5; instructor feedback expected within a week (around 11/12). Next deliverable is the 11/19 milestone. On PACE-ICE: the moshi-finetune LoRA smoke test passed, and Moshi has been run over all 498 FDB v1.5 clips in four conditions (original protocol, 2 s-padded variant, both with the G0 identity gate). FDB's GPT-4o behaviour labels are now computed for all four runs and reproduce the paper's Moshi row within a few points. Headline: the gate removes almost all of Moshi's responses to other-voice background speech (judge: 25% → 1%), none of its responses to same-voice side-talk (26% → 23%), and costs 16–18 points of response to genuine interruptions. The side-talk synthesis pipeline (`synth/`) has run at full scale on both Behavior-SD splits. Validation split (training side): 203 events, 1,827 voice-cloned renders (same-voice clones score 0.82 ECAPA cosine against the user, other voices 0.33), three 1,014-clip training mixes with alignments, and a 468-clip FDB-format sanity set. Test split: 126 question-slot events with gpt-4o lines, 1,134 renders (clones 0.80, other voices 0.32) and the 1,512-clip de-shortcut test set `fdb_test_v0`, on which Moshi is mid-answer in 55–61% of the clips and stops for same-voice side-talk (73–83%, clean control 65–74%) about as often as for genuine interruptions (72–89%, control 61–64%): the "before" row. LoRA on the three mixes (`pace/slurm/lora_sidetalk.sbatch`, 2,000 steps, 1 h 43 min each on one H100) and each final adapter over `fdb_test_v0` (11/10): `both` and `acoustic_only` learn the distance cue (near-field speech of any content raises Moshi's stopping by +26 to +36 points over the clean control, far-field speech by +3 to +17), `lexical_only` learns to ignore overlap altogether (every margin −5 to +11, interruptions included), and none separates same-voice side-talk from an interruption at the same distance; every adapter also makes Moshi more talkative (answers 100% of the questions, speaks up after a silence in 29–74% of the clean controls against 10–19% before). The `clean_only` control (same dialogues, no events; judged 11/16) stops for every overlap as much as the mixes do but still answers 25–48% of them (base 38–60%, mixes 3–37%): the all-arms stop is the Behavior-SD style shift, the far-field collapse of answers is the events' doing, and the control separates side-talk from interruptions no better than base; a second seed of the three mixes (VAD only) moves single cells by up to about 15 points and keeps `both`'s distance pattern. One seed, final checkpoint only. FDB's GPT-4o judge over the same four runs (11/12) reads them differently from the VAD proxy: base Moshi answers same-voice side-talk 52–60% of the time, as often as a genuine interruption (39–48%); every adapter cuts that to 5–37% but cuts its answers to interruptions by 15–44 points too, and none separates the two at equal distance, so H2 of the proposal is half met and the judge table, not the stop proxy, is the one to report (the adapters' extra stops are pauses the judge scores as resume). A text-only classifier (gpt-4o on the transcript alone, assistant's name known) settles 90% of the same test set, 0% of the vocative side-talk and 78–100% of the interruptions called addressed, so the separating information is in the words and the fine-tune did not pick it up. Nine text judges with an "ask" option agree (an 8B model reaches 91%; asking concentrates on the cue-less cells), and a user sentence announcing a third party beforehand makes most of them turn their answers to interruptions into "were you talking to me?" rather than into discrimination (only the two small Qwen models go silent, as the adapters did); in the multi-turn version with the clarification after the question (126 events, nine judges), the five large judges use one "No, I was talking to my brother" exchange to clear their remaining side-talk errors without losing interruptions (Sep +16, AUC 0.90 → 0.95), while the four Moshi-sized 7–9B judges generalise it into "overlapping speech is not for me" (Sep −11); the audio version of this experiment on Moshi is the planned main experiment. Linear probes on Moshi's hidden states (11/13–15): the lexical content that settles the decision is readable from layer 16 within a second of the event (AUC 0.98–1.00, matching a bag-of-words baseline at 0.99, generalising across the verbs that carry it), the model's behaviour does not use it (within an arm the probe score is unrelated to whether it responded), and the three adapters read less of it far-field (1.00 → 0.75–0.80, not surviving a change of verb) while distance stays at 1.00, consistent with the shortcut they learned; one seed each and no clean_only probe yet. The audio version of the clarify-once experiment, the planned main experiment (11/15; base Moshi, near-field, 126 events × four conditions, plus two memory conditions × two wordings): one user clarification after a first side-talk does not carry over into Moshi's next turn (same-voice side-talk answered 60–63% in every condition against 58% on the single-segment clip, interruptions 41–48%, ΔSep −9 [−24, +6]), and asked 0.4 s after the clarification who the user was talking to, Moshi reproduces the name or relation in 12–16% of the clips (0–1% without it; 13–24% when the same sentence is said to Moshi directly, the positive control of 11/16), so the memory check shows Moshi's general ceiling on saying back what it was just told rather than the clarification being lost; the behavioural null is what points at training rather than at prompting in audio (`pace/README.md`, "Clarify once, in audio"). Running (11/12): a second seed of the three mixes and a `clean_only` control adapter trained on the same dialogues without events, each with its test-set evaluation queued behind it. The finished runs' audio and the datasets were archived off ICE on 11/12 (`ece6256/` 64 → 49 GB; `pace/README.md`, quota note). Next: the 1,000-step adapters, a text-only upper bound on the lexical cue, a linear probe on Moshi's hidden states, a mix whose assistant channel is Moshi's own speech. See `pace/README.md` and `synth/README.md`.

| deadline | deliverable |
|---|---|
| 11/5 (done) | proposal: 2 pages ACL format plus references |
| 11/19 | milestone: 4 pages ACL plus references; draft Introduction/Background, a running baseline with at least one real result, changes since the proposal and the plan for the last three weeks |
| 12/3 | poster (PDF due the night before) |
| 12/8 | paper (up to 8 pages plus references, Limitations, Ethics, appendices) + code repository |

Work split: the proposal names one area per member (§6), but in practice whoever is free pushes the next item and the team syncs and decides together. Experiments will be cut into several scripts per person and run in parallel on PACE-ICE, so all four allocations get used; the GPU-hour and API figures in the proposal are rough estimates, not a budget.

## Layout

| path | what |
|---|---|
| `ConvAI_Fall2026_Final_Project.pdf` | The instructor's assignment handout (Oct 26, 2026): the five tests a proposal must pass, deliverables, the final-paper rubric, and the code/data requirements |
| `proposal/` | Submitted proposal `proposal_submitted_2026-11-05.pdf`, its source `proposal.tex` / `proposal.bib` (20 entries, 17 cited), `build.sh`, and a `README.md` (Chinese) with the change log, the citation-verification record and where every number in the text comes from |
| `pace/` | PACE-ICE scripts: moshi-finetune environment setup, weight/data download, LoRA smoke-test config and Slurm job, the upstream dependency patch, the Moshi-on-FDB jobs (baseline, 2 s-padded variant, G0 identity gate) with their metric scripts, and per-run metrics, gate tables and Slurm logs under `results/` (`results/summary_all_runs.md` has all four conditions side by side) |
| `synth/` | Side-talk synthesis pipeline (v0): Behavior-SD dialogues indexed for insertion slots, DeepSeek-written event lines (prompt verbatim in `prompts/`, outputs in `events/`), Chatterbox voice-cloned renders, mixing under 12 arms (same/other voice × far/near field × vocative/plain/neutral/interruption) into moshi-finetune stereo training clips and FDB-style test clips, plus a Whisper/ECAPA quality check. Design, commands and status in `synth/README.md` |
| `pilot_R/` | Pilot for the main topic on Full-Duplex-Bench v1.5: ECAPA identity cue per scenario, the G0 window gate, the vocative/far-field shortcut check, Chatterbox voice-clone timing. Results, figure and exact commands in `pilot_R/README_pilot.md`; Table 1 of the proposal comes from `pilot_R/runs/similarity/` and `pilot_R/runs/g0/` |
| `pilot_B/` | Pilot for the former Plan B (ConFormBench closed-loop error persistence, DeepSeek API), dropped from the submitted proposal. Results in `pilot_B/README_pilot.md` and `pilot_B/runs/r2_analysis.md` |
| `选题建议-2026-11-02.md` | Topic survey and recommendation (Chinese): what is already taken in the field, the recommended topic plus three backups, analysis of the two directions from the team doc, both pilot results |
| `pilot_R/fdb`, `pilot_B/conformbench` | Git submodules: [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) @ `3e799c4` (CC BY-NC 4.0) and [ConFormBench](https://github.com/tveigel/conformbench) @ `23cbfd0` (MIT) |

## Clone

```bash
git clone --recursive https://github.com/WYI1223/ece6256-final-project.git
```

The repository is private, so cloning needs a GitHub login that has been added as a collaborator (`gh auth login` or a personal access token). Already cloned without `--recursive`? Run `git submodule update --init`.

## Build the proposal

```bash
cd proposal && bash build.sh
```

Needs `pdflatex` and `bibtex` (any TeX Live). The script writes `proposal/proposal.pdf`, which is git-ignored; the file of record is `proposal/proposal_submitted_2026-11-05.pdf`. For Overleaf, upload `proposal.tex`, `proposal.bib`, `acl.sty` and `acl_natbib.bst`. ACL convention does not count references toward the page limit (body is exactly 2 pages, references on page 3).

## Reproduce the pilots

Not in git (see `.gitignore`): downloaded data, model weights, the 502 G0 muted wavs, and API keys.

**pilot_R** (Python 3.11, torch CPU, speechbrain 1.0.3; exact env and commands in `pilot_R/README_pilot.md`)
1. Download the four FDB v1.5 zips from the Google Drive folder listed in the README into `pilot_R/data/zips/` and unzip into `pilot_R/data/v1_5/`.
2. Download `speechbrain/spkrec-ecapa-voxceleb` from Hugging Face into `pilot_R/runs/models/spkrec-ecapa-voxceleb/`.
3. Run the scripts in the order given in the README (all with `python -I`, from `pilot_R/`).
4. The Moshi baseline on PACE-ICE: `pilot_R/slurm/run_moshi_fdb.sbatch` and `pilot_R/scripts/run_moshi_offline.py` (start with `--limit 3`).

**pilot_B** (Python 3.11; `pip install -e pilot_B/conformbench`)
1. Download `conformbench-data-v1.0.0` from Zenodo and extract it to `pilot_B/data_zenodo/conformbench-data-v1.0.0/`.
2. Copy `pilot_B/env.example` to `pilot_B/conformbench/.env`, fill in your DeepSeek (or other OpenAI-compatible) key and the absolute data path.
3. `pilot_B/scripts/round2_rerun.sh` reruns the round-2 experiments; `scripts/r2_analyze.py` writes `runs/r2_analysis.md`.

The pilot READMEs mention local absolute paths (conda envs, data dirs) from the laptop they ran on; adjust them to your machine.
