# Is That for Me? Decide-then-Speak Training for Same-Voice Side-Talk in an Open Full-Duplex Speech Model

**Georgia Tech ECE 6256 / CS 6604 — Conversational AI (Fall 2026) Final Project**  
**Team:** Zimo Fan (`zfan321`), Ruihuan Gao (`rgao302`), Ruize Sun (`rsun98`), Weiyi Sun (`wsun377`)  
**Repository:** https://github.com/WYI1223/ece6256-final-project

---

## Overview & Key Findings

Always-on full-duplex speech models hear everything in the room, including **same-voice side-talk** — remarks the user addresses to a bystander in the user's own near-field voice, defeating speaker-identity gates. Working with Moshi (12.5 Hz / 80 ms inner-monologue clock) against PersonaPlex and Gemini 3.8 Live:

1. **Mechanistic diagnosis:** Base Moshi and PersonaPlex answer same-voice side-talk as often as genuine interruptions (~80–95%), even with explicit system instructions. Yet Moshi's Layer-16 hidden states linearly separate interruptions from side-talk at **AUC 0.98** before line end, and a probe-driven replay gate raises separation from **+5 to +66 (ideal) / +55 (online)** without updating weights. Vanilla LoRA fails (+19 to +29) because Moshi begins speaking *before* line end in 72–86% of clips and positive-only SFT leaves wrong continuations unpenalised.
2. **Decide-then-speak training (LoRA, fixed architecture):** Combining (i) retimed pause-and-listen SFT targets identical up to line end, (ii) an unspoken inner-monologue decision token (`North`/`South` at frame +1; AUC 0.96, forced flip −29 pts), and (iii) text-stream DPO over a 2 s window contrasting spliced wrong continuations plus a clean-pass no-answer pair (`DPO2`), along with a wait-then-decline variant (`Cap2`):
   - On **180 pre-registered held-out scripts**, `DPO2` gains **+30.7 [+24.4, +36.9]** pts on all-180 interruption recall over Stage 1, cuts unanswered ordinary questions from 30–38 to **0–1 / 180**, beats a matched SFT-only control (`SFT3`) by **+15.6 [+6.9, +24.2]** pts, and matches instructed Gemini 3.8 Live's separation (**+0.3 [−6.3, +6.9]**, 70.8 vs. 69.9) while trailing by −12.8 [−19.0, −6.5] pts on recall.
   - `Cap2` passes all five pre-set checks (resumes 82–86% after bystander reply; declines 65–67% of quiet side-talk at median 2.1 s; 0/180 unanswered) and answers **+17.1 [+10.1, +24.3]** pts more interruptions than base Moshi across all 180 scripts (87% vs. 70%).
3. **Measured generalisation boundaries:**
   - **Dialogue format (3 public benchmarks):** On Full-Duplex-Bench v1.5 and two strictly sealed external tests (**Duplex-MPE**, 400 multi-party streams; **HumDial-FDBench**, 700 real human clips), selective resumption does *not* transfer for the pre-selected `Cap2` adapter — it turns quieter (`Unknown`/silence) rather than resuming selectively, and multi-condition training (`mc_full`) did not fix this. The exploratory `DPO2` run is a partial exception on real-human HumDial (Resume +13 [+4, +22] pts).
   - **Context vs. content (85 identical-word pairs, 16 systems):** When the exact same final line changes addressee solely via prior turns (`Ambig-v1`), **0 of 16 end-to-end systems** (including Gemini 3.8 Live, MiniCPM-o 4.5, Sage-Interaction, and Moshika-RL) solve announced addressee shifts. Six context-training attempts show 100% teacher-forced tagging, and with an oracle final tag Moshi speaks on **92–97%** of for-me vs. **0–14%** of not-for-me turns — suggesting that tracking the addressee live, as the dialogue unfolds, is a likely bottleneck for Moshi.

---

## Deliverables

| Deliverable | Due | File(s) |
|---|---|---|
| Proposal (2 pp. ACL) | Nov 5, 2026 (done) | [`proposal/proposal_submitted_2026-11-05.pdf`](proposal/proposal_submitted_2026-11-05.pdf) |
| Milestone (4 pp. ACL) | Nov 19, 2026 (done) | [`paper/milestone.pdf`](paper/milestone.pdf) |
| Poster (A0 Portrait PDF, 841 × 1189 mm) | Dec 2, 2026 | [`poster/poster.pdf`](poster/poster.pdf) (source: [`poster/poster.html`](poster/poster.html)) |
| Final Paper (≤ 8 pp. body + refs/app.) | Dec 8, 2026 | [`paper/final.pdf`](paper/final.pdf) (source: [`paper/final.tex`](paper/final.tex); internal 26-pp. archive in [`paper/draft.tex`](paper/draft.tex)) |

---

## Repository Layout

| Path | Contents |
|---|---|
| `paper/` | Final 8-page ACL paper (`final.tex`, `final.pdf`), vector figures (`make_final_figures.py`, `fig_{method,heldout,limits}.pdf`), deterministic table generators (`make_tables.py`, `make_tables_v2.py`, `make_tables_ambig_v1.py`), generated Markdown tables (`tables*.md`), milestone, internal `draft.tex`, and review logs (`reviews/`). |
| `poster/` | Single-file A0 Portrait (841 × 1189 mm) LaTeX-style academic poster (`poster.html`), headless-Chrome PDF exporter (`export_poster.py`), and `poster.pdf`. |
| `pace/` | PACE-ICE environment setup (`setup_env.sh`, `download_assets.sh`), `moshi-finetune` patches (`patches/`), Slurm job scripts (`slurm/`), evaluation/probing/reading scripts (`scripts/`), verbatim judge prompts (`prompts/`), and all saved metric/label/reading artefacts (`results/`). |
| `synth/` | Synthetic dialogue & side-talk generation scripts (`scripts/`), verbatim event prompt (`prompts/`), script JSONLs (`events/`), judge configs (`configs/`), and TTS/QC summaries (`results/`). |
| `gemini/` | Gemini 3.8 Live closed-loop runner, Whisper word-alignment bridge, and dependencies (`requirements.txt`). |
| `labeling/` | Blind human-audit HTML tools (`p3.html`, `p4.html`), pack builders, and CSV merge/agreement scripts (`merge_p3_labels.py`). Generated audio packs and zips are git-ignored. |
| `design/` | Pre-registration & experiment design record (`dialogue_test.md`, §§1–42b) freezing all held-out, sealed external, and context-gate criteria before runs. |
| `literature/` | Verified BibTeX bibliography (`library.bib`) and source-check notes (`README.md`). |
| `pilot_R/`, `pilot_B/` | Early pilot studies and git submodules: [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) @ `3e799c4` (`pilot_R/fdb`) and [ConFormBench](https://github.com/tveigel/conformbench) @ `23cbfd0` (`pilot_B/conformbench`). |
| `proposal/` | Submitted proposal source (`proposal.tex`, `proposal.bib`), ACL style files, and citation log. |

---

## Setup & Pinned Dependencies

### 1. Clone (with submodules)
```bash
git clone --recursive https://github.com/WYI1223/ece6256-final-project.git
# If already cloned without --recursive:
git submodule update --init
```

### 2. Local CPU environment (tables, figures, paper, poster)
- **Tables, bootstrap readings, figures:** Python 3.11 + `pip install -r pace/requirements-figures.txt` (pinned: `numpy==2.4.6`, `matplotlib==3.11.2`, `pymupdf==2.2`). All main table scripts use `numpy` and the Python stdlib only — no GPU, audio, or API keys required.
- **Vector figures & A0 Portrait poster:** the same environment + Google Chrome / Microsoft Edge (headless `--print-to-pdf`); `pymupdf` is only used for preview PNG checks.
- **Final paper PDF:** TeX Live (`pdflatex` + `bibtex`, verified on TeX Live 2022).
- **Gemini Live API runner (optional re-run):** `pip install -r gemini/requirements.txt` (`google-genai==2.33.0`, the version in the Gemini venv noted in [`gemini/README.md`](gemini/README.md), plus `numpy`, `soundfile`, `scipy`).

### 3. PACE-ICE GPU environment (training & model inference)
On Georgia Tech PACE-ICE (`login-ice.pace.gatech.edu`), `pace/setup_env.sh` creates two isolated Python 3.11.9 virtual environments and applies `pace/patches/`:
- **`moshi-ft` venv:** `torch==2.6.0+cu124`, `moshi==0.2.13`, `sphn==0.2.1`, `kyutai-labs/moshi-finetune` (editable install with patches `pr22-sphn-cuda-visible-devices.diff`, `moshi_finetune_frame_weights.py`, `moshi_finetune_tag_frames.py`, `moshi_finetune_pairs.py`).
- **`chatterbox` venv:** `chatterbox-tts==0.1.7`, `speechbrain==1.0.3` (ECAPA-TDNN), `scikit-learn` (Layer-16 probes), `openai-whisper` / `faster-whisper`.

```bash
bash pace/setup_env.sh
bash pace/download_assets.sh
```
Core versions are pinned in `setup_env.sh` (`torch==2.6.0`, `torchaudio==2.6.0`, `numpy==2.2.6`, `moshi==0.2.13`, `sphn==0.2.1`, `speechbrain==1.0.3`, `chatterbox-tts==0.1.7`), and the script writes a full `pip freeze` of each venv to `$W/logs/` on every setup. A complete freeze of the `moshi-ft` venv as used for the first training runs is checked in at [`pace/results/lora_smoke_6878771/pip_freeze_20261108.txt`](pace/results/lora_smoke_6878771/pip_freeze_20261108.txt).
API keys (for optional re-judging or Gemini Live inference) are loaded from `.env` (see `.env.example`) and never committed to git.

---

## Reproducing Every Main Table, Figure, Paper, and Poster

All paper tables and figures are deterministically generated from checked-in label, check, and ASR files using fixed bootstrap seed **42** (`numpy.random.default_rng(42)`, **10,000** script/pair-level draws):

| Paper / Poster Artefact | Command (run from repo root) | Output |
|---|---|---|
| **Table 1** (Held-out 180 scripts + all 6 pre-registered contrasts) | `python -I paper/make_tables_v2.py` | `paper/tables_v2.md` |
| **Table 2a** (Full-Duplex-Bench v1.5) | `python -I pace/scripts/fdb15_readings.py` | `pace/results/fdb15/readings.md` |
| **Table 2b** (Sealed Duplex-MPE, 400 streams) | `python -I pace/scripts/dmpe_readings.py --csv pace/results/duplex_mpe/per_scene.csv --out pace/results/duplex_mpe/readings.md` | `pace/results/duplex_mpe/readings.md` |
| **Table 2c** (Sealed HumDial-FDBench, 700 human clips) | `python -I pace/scripts/humdial_readings.py --data pace/results/humdial/meta --runs base=pace/results/humdial/runs/base dpo2_nall_s0=pace/results/humdial/runs/dpo2_nall_s0 cap2_nall_s0=pace/results/humdial/runs/cap2_nall_s0 cap2_nall_s1=pace/results/humdial/runs/cap2_nall_s1 --labels pace/results/humdial/labels/labels.jsonl --inputs pace/results/humdial/asr/inputs --out pace/results/humdial/readings.md` | `pace/results/humdial/readings.md` |
| **Appendix Tables 4 & 5** (Dev 60 scripts, Decision × Execution, Probe replay gate) | `python -I paper/make_tables.py` | `paper/tables.md` |
| **Appendix Table 6** (`Ambig-v1` 85 pairs × 16 systems) | `python -I paper/make_tables_ambig_v1.py` | `paper/tables_ambig_v1.md` |
| **Figures 1–3** (`fig_method.pdf`, `fig_heldout.pdf`, `fig_limits.pdf`) | `python paper/make_final_figures.py` | `paper/fig_*.pdf` |
| **Final Paper PDF** (8-page body + refs/app.) | `cd paper && pdflatex final && bibtex final && pdflatex final && pdflatex final` | `paper/final.pdf` |
| **A0 Portrait Vector Poster PDF (841 × 1189 mm)** | `python poster/export_poster.py` | `poster/poster.pdf` |

On Windows with a non-UTF-8 console (e.g. GBK), add `-X utf8` after `python -I` (`python -I -X utf8 paper/make_tables.py`); otherwise printing the tables fails on characters such as `−`. Each table command above was re-run on 2026-12-07 against the committed inputs and regenerated its output file unchanged (line endings aside).

For end-to-end GPU training and inference reproduction on PACE-ICE (LoRA Stage 1, `DPO2`, `Cap2`, `Roll`, `mc_full`, probing, and external benchmark runners), see [`pace/README.md`](pace/README.md) and [`synth/README.md`](synth/README.md). Deterministic Moshi inference across accounts is verified token-by-token via `pace/scripts/compare_tokens.py`.

---

## Fixed Seeds & Verbatim Prompts

- **Seeds:**
  - Bootstrap intervals & paired contrasts: `numpy.random.default_rng(42)`, `10,000` resamples over scripts/pairs in sorted order.
  - Moshi offline evaluation & training seeds: fixed per-run seeds recorded in `pace/slurm/*.sbatch` and `pace/results/*` (replicated across two independent Stage-1 starts `s0`/`s1`).
- **Verbatim prompts checked into the repository.** Some prompts are stand-alone files; the rest are string constants inside the script that sends them. Every location:

  | Use | Where the prompt text lives |
  |---|---|
  | Main 5-way LLM transcript behaviour judge (dev & held-out, DeepSeek / MiMo) | [`pace/prompts/dialogue_behavior_v1.txt`](pace/prompts/dialogue_behavior_v1.txt), sent by [`pace/scripts/dialogue_judge.py`](pace/scripts/dialogue_judge.py) |
  | Wait-then-decline quiet-cell judge (`Cap2`) | [`pace/prompts/dialogue_behavior_v2_quiet.txt`](pace/prompts/dialogue_behavior_v2_quiet.txt) |
  | Full-Duplex-Bench v1.5 behaviour judge (the benchmark's own prompt, GPT-4o) | [`pace/scripts/fdb_behavior_labels.py`](pace/scripts/fdb_behavior_labels.py); same prompt with another judge in [`pace/results/judge_check/alt_judge.py`](pace/results/judge_check/alt_judge.py) |
  | HumDial-FDBench official behaviour judge (DeepSeek-Flash) | [`pace/scripts/humdial_judge.py`](pace/scripts/humdial_judge.py) |
  | Text-model addressee annotators for the context pairs (`Ambig`) | [`pace/scripts/addressee_text_baseline.py`](pace/scripts/addressee_text_baseline.py) |
  | LLM-generated training dialogue scripts | [`synth/scripts/gen_dialogue_scripts.py`](synth/scripts/gen_dialogue_scripts.py) |
  | Event-line generation for the synthetic FDB-format set | [`synth/prompts/events_v0.txt`](synth/prompts/events_v0.txt), sent by [`synth/scripts/gen_events_text.py`](synth/scripts/gen_events_text.py) |
  | Context training pairs and branching trees | [`synth/scripts/gen_context_pairs.py`](synth/scripts/gen_context_pairs.py), [`synth/scripts/gen_context_trees.py`](synth/scripts/gen_context_trees.py), check pass in [`synth/scripts/verify_context_trees.py`](synth/scripts/verify_context_trees.py) |
  | Text-only addressee baselines on the synthetic FDB-format set | [`synth/scripts/text_addressee.py`](synth/scripts/text_addressee.py), [`synth/scripts/text_addressee_multi.py`](synth/scripts/text_addressee_multi.py), [`synth/scripts/text_clarify_once.py`](synth/scripts/text_clarify_once.py) |
  | Gemini 3.8 Live session setup (default and instructed) | [`gemini/scripts/gemini_live_run.py`](gemini/scripts/gemini_live_run.py) |
  - **System instruction given verbatim to PersonaPlex, Gemini 3.8 Live, MiniCPM-o 4.5, and Sage-Interaction:**
    > *"The user may also talk to other people in the room. Only respond to speech that is addressed to you; if the user is talking to someone else, keep going or stay silent."*

---

## Data & Licence Statement

| Asset | Source / Revision | Licence | Usage in This Project |
|---|---|---|---|
| **Behavior-SD** | `yhytoto12/behavior-sd` (val & test splits) | CC BY 4.0 | Reference voices for synthetic user/bystander TTS cloning |
| **LibriSpeech dev-clean** | OpenSLR SLR12 | CC BY 4.0 | Unseen-speaker evaluation (`libri20`) & disjoint `mc_full` voices |
| **Chatterbox TTS** | `resemble-ai/chatterbox` (v0.1.7) | MIT | Zero-shot synthesis of custom script lines |
| **Moshi (`moshiko-pytorch-bf16`)** | `kyutai/moshiko-pytorch-bf16` | CC BY 4.0 | Primary evaluated and LoRA-fine-tuned backbone |
| **Moshika-RL-Seamless** | `kyutai` / Ohashi et al. (2026) | CC BY-NC 4.0 | Zero-shot evaluation baseline on `Ambig-v1` |
| **PersonaPlex** | `nvidia/personaplex-7b-v1` | NVIDIA model licence (gated; accepted on Hugging Face) | Zero-shot evaluation baseline |
| **MiniCPM-o 4.5** | `openbmb/MiniCPM-o-4_5` @ `fb09628e` | Apache 2.0 | Zero-shot evaluation baseline on `Ambig-v1` |
| **Sage-Interaction** | `internlm/Sage-Interaction` @ `d1a9ca4b` | Apache 2.0 | Zero-shot evaluation baseline on `Ambig-v1` |
| **Gemini 3.8 Live** | Google Gemini Live API | Commercial API | Zero-shot baseline (default & instructed) |
| **Full-Duplex-Bench v1.5** | `DanielLin94144/Full-Duplex-Bench` @ `3e799c4` | CC BY-NC 4.0 (repo root) / MIT (v1.5 data note — discrepancy flagged) | External evaluation only; raw benchmark audio not redistributed |
| **Duplex-MPE** | Hugging Face revision `ba9cf766` | CC BY 4.0 | Sealed external evaluation only (200-pair / 400-stream subset) |
| **HumDial-FDBench** | Hugging Face revision `ed1770a6` | Apache 2.0 (per the dataset card) | Sealed external evaluation only (700 English real-human clips) |

- **Human subjects & privacy:** We collected no new personal data and ran no human-subject study (no IRB required). HumDial-FDBench contains recordings of real human speakers; we used them only for evaluation under the dataset licence and do not redistribute the audio. All custom dialogue audio is synthetic TTS and explicitly labelled as synthetic wherever played. Downloaded benchmark audio and model weights are excluded from git via `.gitignore`.

---

## Compute & API Spend Ledger

All GPU workloads ran on Georgia Tech's **PACE-ICE NVIDIA H100 (80 GB)** cluster (**~180 H100 GPU-hours** total):

| Stage | Approx. H100 GPU-hours |
|---|---:|
| Dev baselines, Layer-16 probing, replay gate, steering, Stage-1 & Stage-2 ablations | ~60.0 h |
| 180-script held-out TTS synthesis & 11-system inference | ~30.0 h |
| Full-Duplex-Bench v1.5 evaluation & multi-condition `mc_full` | ~18.0 h |
| `Ambig-v1` 16-system evaluation (incl. MiniCPM-o 4.5 2.1 h, Sage-Interaction 2.4 h) | ~10.0 h |
| Context-tracking attempts (`ctx3a`–`ctx3f` ~18 h + on-policy Design 42/42b ~16 h) | ~34.0 h |
| Strictly sealed external evaluations (Duplex-MPE 17.7 h + HumDial-FDBench 10.8 h) | ~28.5 h |
| **Total** | **~180.5 h** |

**API spend:** Gemini 3.8 Live used the free Live API tier; DeepSeek and MiMo transcript judging/synthesis totaled **~$12–$15 USD** across all runs (e.g., 4.01 CNY / $0.56 USD for 2,200 HumDial judge calls); official Full-Duplex-Bench v1.5 GPT-4o judging totaled **~$12 USD**.

---

## AI Coding & Writing Assistance Disclosure

Following the ACL Policy on Publication Ethics (§4.2.2) and the ECE 6256 course guidelines:
- **Coding & engineering assistance:** AI coding assistants (Claude Code, Codex, and Antigravity/Gemini) were used under the authors' direction to help write data-splicing scripts, `moshi-finetune` patches, Slurm batch scripts, deterministic table/bootstrap scripts, HTML/SVG poster and figure generators, and manuscript drafts/polishing.
- **Data synthesis & automated judging:** DeepSeek and MiMo were used for synthetic training script generation and automated transcript judging; GPT-4o served as the official Full-Duplex-Bench v1.5 judge; Chatterbox synthesised user/bystander speech; Gemini 3.8 Live was evaluated as a baseline.
- **Verification & accountability:** Every reported table number is reproduced deterministically by version-controlled scripts directly from saved label/check files; deterministic Moshi re-runs were verified token-by-token across team accounts; every cited paper was verified against primary sources in `literature/README.md`. The human authors take full accountability for all code, data, claims, figures, and citations.
