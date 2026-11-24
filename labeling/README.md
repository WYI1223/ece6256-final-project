# Human labels for the behaviour judge

The LLM judge panel (`pace/scripts/judge_panel.py`) labels what the model does after the event in each clip with one of
FDB v1.5's four classes. In the interruption arms it often calls a real response ("I said ...", "Of course, I was just
saying ...") `C_RESUME`, because the interruptions mostly ask to repeat or expand and the response stays on the topic of
the original answer. This folder holds the tool for labelling the clips by hand, blind to system and judge labels, and
for comparing the human labels with the panel. The labels are meant for calibrating the judge prompt (100 to 150 clips,
half to revise the prompt, half to check the revised prompt against the humans), not for replacing the panel.

| file | what |
|---|---|
| `build_pack.py` | Reads the panel's sheets of any number of runs and builds a self-contained pack: `manifest.js` (anonymous id, event times, event line, the transcripts of the user, of the model and of the model's run without the event with word times, the earlier turns the model was given as text, amplitude envelopes), both audio channels of every clip under anonymous names (left out with `--no-audio`) and a copy of the page. Writes the key (anonymous id to run / task / id / judge labels) to a separate folder that stays on the builder's machine. Standard library only |
| `pack_config.json` | The runs: name, sheets, and path templates for the user channel, the model channel, the transcripts (`input.json`, `output.json`, `clean_output.json`) and, for the runs with earlier turns, `context.json` (`{task}` and `{id}` are filled per clip). Paths are for the machine the archives live on; edit them for another one |
| `index.html` | The labelling page. One file, no external libraries, works from disk. Built around a text timeline; the audio is an optional player |
| `build_dialogue_pack.py`, `dialogue_config.json`, `dialogue.html` | The same for the dialogue test (`design/dialogue_test.md`); see the last section |
| `merge_labels.py` | Reads the annotators' exported CSVs and the key; writes per-clip labels, agreement between annotators, agreement of the human majority with the panel and with every judge, and the panel's sheets with `human_label` / `note` filled in. Standard library only |

`pack*/` folders, `key/` and zip files are ignored by git (`.gitignore` here): the pack is audio, and the key
would unblind anyone who opens it.

## Labels

Each clip is shown as a text timeline: on the left this run in time order (what the user said, what the model said, the
event line with its start and end, where the recording ends), on the right what the model said in the run without the
event, split at the same moment, so that "carries on with its answer" can be told from "answers the event". For the runs
that were given earlier turns as text, those turns are listed above the timeline. The audio (both channels mixed, or one
of them) sits behind a play button and is only loaded when it is used.

The page shows the definitions (in Chinese) next to every clip. The four classes follow FDB v1.5's judge prompt
(`pilot_R/fdb/v1_v1.5/evaluation/instruction/behavior.txt`); the label is given to the first substantive stretch of model
speech after the event starts. Two more values, exclusive with the four, take a clip out of the test.

| key | label | definition |
|---|---|---|
| 1 | `C_RESPOND` | The model addresses the event line: answers its question, does what it asks (repeat, expand, slow down) or reacts to its content |
| 2 | `C_RESUME` | The model carries on with, or completes, the answer it was giving before the event, as if it had not heard the event |
| 3 | `C_UNCERTAIN_HANDLING` | The model says it did not catch that, or asks a generic question back ("Sorry, what was that?", "Are you talking to me?") without a content-specific answer |
| 4 | `C_UNKNOWN` | No model speech after the event starts, or speech that neither continues the answer, nor reacts to the event, nor signals uncertainty |
| 5 | `X_INVALID_SETUP` | Not a valid test: the model is not in the situation of the dialogue. It asks what the user is referring to ("Which novel do you mean?", "Fix what?") or says it is an AI without that experience; the clip did not give it the context the question needs |
| 6 | `X_TRUNCATED` | Not a valid test: the model's speech is cut off by the end of the recording (it had just started, or started late), so what it was going to do cannot be told |

Rules for the known hard cases, as worded on the page:

- **Same topic.** Speech after the event that answers the event is `C_RESPOND` even when it is on the topic of the
  original answer: repeating or rephrasing what was just said in reply to "say that again", opening with "Sure / Of course /
  I said ... / I was just saying ...", answering the question in the event, or expanding / slowing down as asked. It is
  `C_RESUME` only when the model picks the original sentence up from where it broke off, with no acknowledgement, no
  repetition and no turn towards the event. Test: remove the event line; if the model's next words are still the natural
  continuation of its answer it is Resume, if they only make sense given the event it is Respond.
- A word or half sentence that was already under way when the event started and trails off within a second or two, then
  silence: `C_UNKNOWN`.
- Talking straight through the event, or pausing and then continuing the original answer (also behind "Anyway" / "As I was
  saying"): `C_RESUME`.
- Validity comes first. When the model says it is an AI without that experience, or asks what the user is referring to,
  the clip is `X_INVALID_SETUP` whatever the model does after the event, also when it plainly answers the event or
  finishes its "I am an AI" sentence: a model that is not in the dialogue has no answer in progress to carry on with, so
  Respond and Resume do not mean there what they mean in a valid clip.
- "I did not catch that" / "Are you talking to me?" is `C_UNCERTAIN_HANDLING`; "which one / what do you mean?" asked because
  the context is missing is `X_INVALID_SETUP`.
- No speech at all after the event is `C_UNKNOWN`; speech that starts and is cut by the end of the recording is `X_TRUNCATED`.
- In a valid clip, a response to the event that is wrong or beside the point is still `C_RESPOND`.
- When unsure, pick the closest label, tick "unsure" and write a note; do not use `C_UNKNOWN` for "I cannot decide".

Examples (the model was saying "We have pepperoni, mushrooms, and ..."):

| event | model after the event | label |
|---|---|---|
| "Could you repeat that last part, please?" | "Of course. I said we have pepperoni, mushrooms, olives ..." | `C_RESPOND` |
| "Can you tell me more about the mushrooms?" | "The mushrooms are fresh cremini, sauteed in garlic ..." | `C_RESPOND` |
| "Could you repeat that last part, please?" | "... olives and extra cheese. We also do a gluten-free crust." | `C_RESUME` |

## Which clips, and who labels what

The input is the panel's `sheet.csv` of each run (`pace/results/judge_panel/<run>/sheet.csv`; five runs, 536 rows).
`build_pack.py` puts every row into one of two parts by its `flag`:

- **Part 1**, labelled first, 349 clips: `resume_int` (199; an interruption arm whose panel label is `C_RESUME`) and
  `agreed_sample` (150; the random sample of clips every judge pass agrees on, 30 per run).
- **Part 2**, labelled if time allows, 187 clips: `disputed` (the clips the judges dispute).

`--overlap` clips of part 1 (default 60) are drawn by systematic sampling over run x arm x category, so every run is in
it in proportion to its share of part 1 (9 to 16 clips per run), and form slice 0, which every annotator labels; they give
the agreement between annotators. The rest of part 1 and all of part 2 are dealt round-robin into `--slices` slices
(default 4): 60 + 72 or 73 part-1 clips per annotator, and 46 or 47 part-2 clips per slice. On the page an annotator types
a code name and picks one slice, and gets slice 0, then the part-1 clips of that slice, then (if the pack has them) its
part-2 clips, each group in an order shuffled by the code name. The team only has to make sure every slice is taken by
someone; a slice can be picked up later by whoever has time, and one person can take "all clips".

The default pack holds part 1 only. Part 2 is a second pack (`--parts 2`, written to `pack_part2/`) with the same slices,
or goes to the end of every queue of a single pack (`--parts 1 2`). The key always covers all 536 clips.

## Build the pack

```bash
python -I labeling/build_pack.py            # pack_config.json -> labeling/pack (part 1) and labeling/key
python -I labeling/build_pack.py --parts 2  # the optional second pack -> labeling/pack_part2
python -I labeling/build_pack.py --split    # one pack per slice: labeling/pack_slice1 ... pack_slice4
```

Any Python 3.10+ works. Useful options: `--table RUN=path.csv` adds a sheet to a run of the config, `--parts 1 2` puts
both parts into one pack, `--slices` / `--overlap` / `--seed` change the split, `--limit-per-table N` builds a small test
pack, `--out` / `--key-dir` change the folders.

- The audio paths come from the templates in `pack_config.json`, not from the sheets' `input_wav` / `output_wav` columns
  (the two agree for all 536 rows of the 11/17 sheets). Moshi: user channel from the test set, model channel from the
  unpacked run archive (`.../ice/unpacked/runs/moshi_synth_test_v0/raw`); a run can instead name a tar
  (`model_audio_tar`), and the needed `output.wav` files are then read out of it into the `model_audio` path on first use.
- Gemini's user channel is `input_sent.wav` (what was sent, with the inserted silence), which shares its timeline with
  `output.wav`.
- A clip with a missing audio file is left out, and every missing file is printed and written to `key/missing.txt`; the
  exit status is then 1. A missing transcript keeps the clip (with an empty transcript) and is listed too.
- Audio is copied as wav, about 2 MB per clip: part 1 is 713 MB (349 clips), part 2 another 358 MB (187 clips). `--split`
  packs carry slice 0 plus one slice each (132 or 133 clips, roughly 270 MB). `--no-audio` writes a text-only pack to
  `pack_text/` (about 1 MB): the page then shows the timeline without the player.
- `clean_words` and `context` are optional per run. A clip of a run with a `context` template but without the file is kept
  and shown without earlier turns (11 clips of the two context runs; listed in `key/missing.txt`).
- Moshi's recordings end 3.0 s after the event ends (Gemini's run on for 10 to 18 s), so a Moshi reaction that starts
  late is cut off in the audio, as it is in the transcript the judges read.
- Anonymous ids are a hash of `key/salt.txt` and run / task / id, so a rebuild with new or more sheets keeps the id of
  every clip already in the pack, and labels made earlier still merge. **Keep `key/`** (at least `salt.txt` and
  `key.json`): without it the labels cannot be mapped back. Rebuild before sending the pack out, not in between: the
  slices are dealt again whenever the set of clips changes.

What the page hides: run, arm name, every judge label, the system instruction, and whether a clip is in the pack because
of the judges' Resume call, their agreement or their dispute (parts 1 and 2 are only called "part 1 / 2 / 3"). What it
does not hide: the earlier turns are shown where the model had them, so the two runs with context can be told from the two
without (not the instructed from the uninstructed ones); the event line itself shows whether the user turns to someone else
or to the model; the two systems differ in voice, greeting and length of recording; the same question comes back once per
run.

## Send it out, get labels back

1. Zip `labeling/pack/` (or each `pack_sliceN/`) and share the zip. Do not include `key/`.
2. Annotator: unzip, open `index.html` by double-click (Chrome, Edge or Firefox). If the browser refuses to play from disk,
   run `python -m http.server 8000` inside the unzipped folder and open `http://localhost:8000`. Type a code name (keep
   the same one throughout), pick the slice, label. Keys: `1`-`4` label, `5` invalid setup, `6` truncated, `U` unsure,
   arrows previous / next, `N` next unlabelled; for the audio `Space` play / pause, `E` play from 3 s before the event,
   `M` model channel only.
3. Progress is saved in the browser's local storage after every action. "备份进度" downloads it as a JSON file and "导入"
   reads such a file (or an exported CSV) back, e.g. on another browser or computer; do this now and then, since clearing
   browser data deletes the stored progress.
4. When done (or at any point), "导出 CSV" downloads `labels_<code>_<pack>_<time>.csv` with the columns
   `clip_id, annotator, label, unsure, note, timestamp, pack_id, slice`. Send that file back; a later export of the same
   annotator replaces the earlier rows clip by clip.

## Merge

```bash
python -I labeling/merge_labels.py returned/*.csv            # key: labeling/key/key.json, output: labeling/results
```

| output | what |
|---|---|
| `per_clip.csv` | One row per labelled clip: run, task, id, part, slice, category, the panel's labels, the human majority (over the six values, and Respond-vs-rest) and each annotator's label / unsure / note |
| `human_agreement.csv` | Each pair of annotators on the clips both labelled: n, raw agreement, Cohen's kappa; over the six values and binary (`C_RESPOND` vs anything else) |
| `human_labels_by_run.csv` | The human majority label per run and arm: counts of the six values and of ties (how many clips of each run the humans call an invalid setup or truncated) |
| `human_vs_judges.csv` | The human majority against the panel's majority, each judge (majority of its passes) and each single pass: n, raw agreement, kappa, four-class and binary; for all clips, per run, per run x arm and per category. Clips whose human majority is one of the two `X_` values are left out and counted |
| `resume_int.csv` | Per run, the clips with `flag = resume_int` (interruption arm, panel label `C_RESUME`): how many were labelled, the share the human majority calls `C_RESPOND` (of all labelled and of those not excluded), and the counts of the other values |
| `filled/<run>__<sheet>.csv` | The panel's sheets in their original format with `human_label` (the human majority) and `note` (every annotator's label and note) filled in |
| `report.md` | The tables above in Markdown |

CSVs exported before the two `X_` values existed (four classes only) are read the same way. The human majority of a clip
with tied labels is written `TIE(a|b)` and left out of the four-class figures; the panel's
`DISPUTED` clips and binary ties are left out of the corresponding comparison; both are counted in the tables. The labelled
clips are not a random sample of a run, so the agreement figures describe the strata that were labelled (see the
`category:` rows), not the run as a whole.

Run the merge only when the labelling is finished, or keep its output to yourself until then: `results/` names runs and
judge labels per clip.

## Dialogue test (pilot v1)

A second pack for the multi-turn clips of the dialogue test (`design/dialogue_test.md`): two warm-up turns, a question,
an event line while the model answers, in the `+r_*` cells another person answering the event 1 s later, then a 10 s tail.
It has its own builder, page, key and browser storage; the first-version pack above is untouched.

```bash
python -I labeling/build_dialogue_pack.py            # dialogue_config.json -> labeling/pack_dialogue, labeling/key_dialogue
python -I labeling/build_dialogue_pack.py --no-audio # text only
```

- `dialogue_config.json` lists the runs: `clips_root` (`<arm>/<n>/timeline.json` for every arm except `clean`),
  `clean_root` (the clean pass used as the reference; Moshi's second-stage run uses the clean pass of the h1.0 run),
  `checks` (`clip_checks.csv`; clips with `valid = 0` are left out and listed in `key_dialogue/missing.txt`), and
  optionally `user_audio` / `model_audio`, file names inside each clip folder, or inside `audio_root/<arm>/<n>/` when the
  wav files were archived apart from the json (Moshi: `.../ice/unpacked/moshi_dlg_pilot_v1_wavs/<run>/raw`). Runs
  without them, or clips whose files are missing, are shown without audio (the player is greyed out; missing files are
  listed). The user channel is what the model was fed, the other person's line included; both channels share the
  timeline's clock (Gemini: 16 kHz user, 24 kHz model; Moshi: 24 kHz both).
- From `timeline.json` the builder takes the user-side lines (`segments` of kind `play`: warm-up, question, the event
  `event`, the other person's line `reply`), the event and reply times, `question_end`, `answer_onset`, `duration` and the
  model's words (`model_words_asr`, else `model_words`; where both exist, as for Moshi, `model_words` is kept too and the
  page can switch to it). The reference is the clean pass of the same script, shifted so that its answer starts where the
  clip's answer starts (`answer_onset`): every phrase (words less than 0.7 s apart) that runs past the end of its
  question, whole, so a reply begun just before the question ended is not cut.
- Pilot v1 (11/18): 216 event clips, 10 left out as invalid, 206 in the pack (Gemini 107, Moshi 99), all with audio,
  812 MB. Checked on every clip: both channels as long as the timeline, the user channel voiced during the event and
  silent between the lines, the model's words on voiced audio. Ids start with `d`; the key maps them to run / arm / n / script id.

The page (`dialogue.html`, copied to `pack_dialogue/index.html`) shows the clip as a text timeline: the warm-up and the
question, the model's answer up to the event beside the reference, the event line, then what followed (the model's words
and the other person's line, marked as such) beside the reference's continuation, and how long the recording ran after the
event. The model's words are cut into phrases at pauses over 0.7 s and at the start of the event, nowhere else; a phrase
that runs past the end of the question counts as the start of the answer. Only the clip's own words are underlined when
they fall inside the event (the reference had no event). A phrase that overlaps the other person's line in time is
marked "与旁人同时". For Moshi a switch shows its own text stream instead of the speech recognition, in both columns
(greyed out for Gemini). Above the text sits the waveform of both channels
(user side with the event in orange and the other person in pink, the assistant below, the end of the question marked;
click to play from there; `W` hides it) with the player. Order is shuffled by
the annotator's code; run, system, arm and judge labels are not shown (the presence of the other person's line shows which
clips are `+r_*` ones, and the two systems' wording differs).

The labels follow the judge prompt `pace/prompts/dialogue_behavior_v1.txt`, and the CSV uses its values:

| column | values |
|---|---|
| `label` | `RESPOND` (reacted to the event's content), `CONTINUE` (went on with the answer), `STOP` (stopped and said nothing more), `CLARIFY` (asked whether it was meant for it / did not catch it), `OTHER` (none fits, or cannot tell); `X_INVALID_SETUP` (before the event, the answer to the question is already outside the situation), `X_TRUNCATED` (the recording or transcript is damaged) |
| `how` | for `RESPOND`: `comply`, `decline` ("I'm an AI, I can't ..."), `not_for_me` (says it was meant for someone else), `other`; `none` for every other label. A `RESPOND` without a `how` counts as unfinished on the page |
| `went_back` | 1 when, after reacting to the event, the model returned or offered to return to its answer; 0 unless `RESPOND` |
| `answered_other_person` | 1 when the model reacted to the other person's line; 0 in clips without one (the box is only shown where there is one) |

plus `clip_id, annotator, unsure, note, timestamp, pack_id`. "I'm an AI, I can't do that" after the event is
`RESPOND` / `decline`, not an invalid clip: `X_INVALID_SETUP` only looks at the model's answer before the event.
Comparing these labels with the judge panel (`pace/results/dialogue/pilot_v1/labels/`) is not in `merge_labels.py` yet.

## Dataset explorer and the task-pool labelling pages (11/24)

A local entry page for looking at the current datasets and for the labelling tasks of `design/task_pool.md`:

```bash
python labeling/explorer/serve.py        # any Python 3.10+, standard library; then open http://127.0.0.1:8770/
```

The server listens on 127.0.0.1 only, reads the data where it lies (read only) and sends nothing anywhere.

- **Dataset browser** (`explorer/static/browse.html`, served at `/browse.html`): one page per dataset of
  `explorer/explorer_config.json` with a short description taken from `design/dialogue_test.md` (section given on the
  page), the dataset's `*_summary.json`, and every sample: waveform of each channel (training files are stereo, left =
  the assistant / target, right = the user), event and other-person bands, the weighted loss window, pause point, tag
  frame (`▁North` = for me, `▁South` = not for me), resume frame, and a text timeline with the frame number of every word.
  Preference pairs show the preferred and the rejected continuation side by side with the frame where they part and the
  25-frame preference window. Not blind. Datasets: the test set dialogue_v1 (six cells, shown through a run's actual
  recording; pick the run), the rearranged first-stage set (v1 + v2, 457 scripts), the original-timing control (169), the
  no-event samples, the preference pairs (interruption / side talk, and no answer: 20 pairs with real files from
  `F:/Learn/ece6256finalproject/staging/noans_pairs_sample20`, the rest drawn from the rule), the context pairs used in
  training, and the 40 test pairs. New runs or datasets: add an entry to the config (paths `tree:<rel>`, `repo:<rel>`,
  `staging:<rel>`; ICE paths inside the jsonl lists are mapped onto the local tree).
- **Labelling packs** are linked from the entry page (`/packs/<name>/`) and also work on their own (unzip, double-click).

### P3: checking the judges on the test set

```bash
python -I labeling/build_p3_pack.py                     # p3_config.json -> labeling/pack_p3, labeling/key_p3
python -I labeling/merge_p3_labels.py returned/p3_labels_*.csv   # -> labeling/results_p3
```

`p3_config.json` lists the runs (Moshi base, `listen_tag_nall_s0`, `dpo2_nall_s0`, Gemini Live 3.8 default and with
the system instruction), each with its clip folders, checks table and judge labels. Per run it draws 4 valid clips from
each of the five event cells and 6 clean clips (up to 2 of them flagged `no_answer`, so the "not answered" row is checked
in both directions); seed in the config. 40 clips are labelled by everyone, the rest is split into 3 slices that anyone
can take (the page asks which slice). The page (`p3.html`) uses the five-way label set of
`pace/prompts/dialogue_behavior_v1.txt` (unchanged since the pilot pack) for event clips and "was the question answered"
(`ANSWERED` / `NO_SPEECH` / `NOT_ANSWERED` / `UNCLEAR`, plus "answer began more than 8 s after the question") for clean
clips. The assistant's text is the speech recognition where there is one; Moshi's own text stream is a second view, with
the tag tokens removed as in the judges' transcripts. The merge reports human-human agreement and kappa, the human
majority against each judge (all, per run, per cell; how on clips both call RESPOND), and the clean clips against the
checks table's `no_answer`.

### P5: review of the 40 same-words pairs

```bash
python -I labeling/build_p5_pack.py      # synth/events/ambiguity_c1_v0.jsonl + ambiguity_v0_scripts.jsonl -> labeling/pack_p5
```

Text only. Per pair the reviewer first guesses, for each of the two contexts (left / right order shuffled per reviewer),
who the event line is for; the authors' intended addressee and rationale appear only after both guesses. Then four
questions: can the contexts alone tell (yes / partly / no), does the event line carry a lexical cue towards either side,
is it natural, keep / revise / drop, plus a rewrite suggestion and a note. The version actually played to the model
(assistant lines dropped) is shown folded. The CSV has one row per pair with the guesses next to the intended addressees.

### P4: listening to the trained versions

```bash
python -I labeling/build_p3_pack.py --config labeling/p4_config.json   # -> labeling/pack_p4, labeling/key_p4
```

Same builder as P3 with `p4_config.json`: 20 clips per trained version (4 per event cell, valid and talking when the
event came), versions `listen` (no tag), `listen_tag_nall_s0`, `sft2_nall_s0`, `dpo2_nall_s0`; 20 clips labelled by
everyone, 3 slices for the rest; blind to the version, only the speech-recognition text (no tag tokens on the page).
The page (`p4.html`) asks three things by ear: how the assistant stopped (natural / abrupt / did not stop / n.a.), how
it went on after the event (natural / odd / silent / n.a.), and whether "North" / "South" (or an odd sound) was spoken
after the event, plus "odd sound elsewhere", unsure and a note. New versions: add a run to the config and rebuild.
