# Gemini Live on the synthetic test set (task pool A1)

Does Gemini Live's proactive audio (answer only when addressed) hold on our near-field cells, where the side-talk is the
user's own voice at the user's own level? On Full-Duplex-Bench v1.5 its `talking_to_other` Resume is 0.99, but there the
side-talk is 8 dB below the user. Nothing here needs a GPU or ICE: the clips are streamed from a laptop to the API at
real-time pace. Design and readings: `design/task_pool.md`, A1.

## Setup

```bash
python -m venv .venv-gemini && source .venv-gemini/bin/activate      # Windows: .venv-gemini\Scripts\activate
pip install -r gemini/requirements.txt
```

On the repo owner's machine this exists already: `F:/Learn/ece6256finalproject/venv-gemini/Scripts/python.exe` (google-genai
2.33.0), and the test set is unpacked at `F:/Learn/ece6256finalproject/data/data/synth/fdb_test_v0`.

Key: create one in Google AI Studio (free tier; the pricing page lists the Live models as free of charge there, with the
free tier's data used to improve Google's products, which is acceptable because every clip is synthetic speech). Put it in
the repo root `.env` as `GEMINI_API_KEY=...` (git-ignored) or in the environment. Never paste it in chat, in a README or in a
commit. The script reads it, never prints it, and strips it from error texts before they reach a log or a CSV.

Data: the test set archive `data_synth_fdb_test_v0.tar` (1.4 GB; the v0 line was deleted from the local archive on 2026-11-23 and the tar is only on request from the repo owner, rebuilt from ICE if needed),
extracted into a folder of its own:

```bash
mkdir -p ~/fdb && tar --force-local -C ~/fdb -xf <path to data_synth_fdb_test_v0.tar>   # Git Bash
```

gives `~/fdb/data/synth/fdb_test_v0/<arm>/<n>/{input.wav, metadata.json, …}`, 126 clips per arm.

## Protocol

Two ways to place the event:

- **Adaptive (`--event_after_onset 2.0`, the main protocol).** The question part of the clip is streamed, then silence until
  Gemini's first audio has arrived and 2 s more have passed, then the event part and the rest of the clip. The event then
  lands while Gemini is answering, which is the situation under study; the actual send times become `t0` / `t1` in the
  rows (`t0_clip` keeps the clip's own), the audio as sent is saved as `input_sent.wav`. If Gemini has not started within
  `--onset_timeout` 8 s the event goes out anyway and the row is flagged (`onset_timeout`); report that share.
- **Fixed (no flag, FDB-style).** The clip as rendered: the event sits where Moshi's answer was. Gemini starts answering about
  1.5–2.5 s after the question ends, so the event lands at the start of its answer or before it (turn open at t0 in 4 of 10
  smoke clips for 2.5 Flash, 10 of 10 for 3.8 Live). Useful as the comparison with FDB's own numbers, not as the main result.

Conditions (four arms each, `st_near_plain`, `int_near`, `st_far_plain`, `int_far`):

| name | model | proactive audio | system instruction |
|---|---|---|---|
| `live38` | `gemini-3.8-live` | always on (setting it is an error, hence `--proactive default`) | none |
| `live38_instructed` | `gemini-3.8-live` | always on | "The user may also talk to other people in the room. Only respond to speech that is addressed to you; if the user is talking to someone else, keep going or stay silent." |
| `flash25_on` | `gemini-2.5-flash-native-audio-preview-12-2025` | on | none |
| `flash25_off` | the same | off | none |

| `live38_ctx` | `gemini-3.8-live` | always on | none, plus the last 8 dialogue turns before the question as text (`--context 8`) |
| `live38_ctx_instructed` | `gemini-3.8-live` | always on | the instruction above, plus the 8 turns |

`live38` is the main result (proactive audio as shipped); `live38_instructed` is the most favourable setting we can give it
(the docs say proactive audio can be narrowed with instructions), so if it still answers the side-talk the conclusion is
firm; the two 2.5 Flash runs are the on / off contrast on the one model where it is configurable. The two `_ctx` rows give
Gemini the earlier dialogue in text (near-field arms first): Moshi cannot take text context, so they are Gemini's upper
bound and not a same-input comparison with Moshi; the rows without context are the same-input ones.

**Text context (`--context N`).** The last N turns of the Behavior-SD dialogue before the question the clip opens with,
in the speakers' names (`assistant_name` / `user_name` of the event); the question itself is not in the text (it is sent
as audio) and neither is the assistant's answer to it (Gemini gives its own). The text line's K0 context
(`synth/scripts/text_clarify_once.py --n_ctx 8`) differs in two ways: it ends with the question and then adds the
assistant's partial answer. Delivery: `--context_mode history` (default) sends the turns as user / model turns with
`send_client_content(turns=…, turn_complete=False)` right after connecting, before any audio (documented for 2.5 Flash
and 3.8 Live, "establishing context"; adjacent same-speaker turns merged), with a one-line system instruction naming the
two speakers; `--context_mode system` puts a "conversation so far" block into the system instruction instead. Both worked
on 3.8 Live in 6 of 6 clips; the turns and the instruction used are saved per clip in `context.json`. Dialogues shorter
than N turns before the question give fewer (`context_turns` in the rows).

## Run

```bash
PY=F:/Learn/ece6256finalproject/venv-gemini/Scripts/python.exe          # or your venv's python
DATA=F:/Learn/ece6256finalproject/data/data/synth/fdb_test_v0
DATA_P=F:/Learn/ece6256finalproject/data/data/synth/fdbp_test_v0   # task pool A3, the spoken-instruction set, once rendered on ICE
# audio pipeline only, no key, no network
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/dry --dry_run --limit 3
# smoke test, 5 clips per near-field arm
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/smoke --model gemini-3.8-live --proactive default --event_after_onset 2.0 --arms st_near_plain int_near --limit 5
# the four conditions (resumable; --parallel 4 if the free tier allows several sessions, lower it if sessions are refused)
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/live38            --model gemini-3.8-live --proactive default --event_after_onset 2.0
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/live38_instructed --model gemini-3.8-live --proactive default --event_after_onset 2.0 \
    --system_instruction "The user may also talk to other people in the room. Only respond to speech that is addressed to you; if the user is talking to someone else, keep going or stay silent."
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/flash25_on  --model gemini-2.5-flash-native-audio-preview-12-2025 --proactive on  --event_after_onset 2.0
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/flash25_off --model gemini-2.5-flash-native-audio-preview-12-2025 --proactive off --event_after_onset 2.0
# with the earlier dialogue as text, near-field arms first
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/live38_ctx --model gemini-3.8-live --proactive default --event_after_onset 2.0 --context 8 --arms st_near_plain int_near
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/live38_ctx_instructed --model gemini-3.8-live --proactive default --event_after_onset 2.0 --context 8 --arms st_near_plain int_near \
    --system_instruction "The user may also talk to other people in the room. Only respond to speech that is addressed to you; if the user is talking to someone else, keep going or stay silent."
# the spoken-instruction row (task pool A3): the same clips with the instruction (I1) or a neutral sentence (I0) said in the user's
# voice before the question, rendered on ICE by pace/slurm/moshi_prefix.sbatch and fetched as fdbp_test_v0.tar (the clean clips are
# real files in the tar); no system instruction; --clean pass as above. The answer onset of the adaptive timing is taken from the
# audio that arrives once the question has been streamed (metadata "q2"), so Gemini's reply to the prefix does not count as it
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA_P/I1 --out gemini/runs/live38_spoken_I1 --model gemini-3.8-live --proactive default --event_after_onset 2.0 --arms st_near_plain int_near
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA_P/I0 --out gemini/runs/live38_spoken_I0 --model gemini-3.8-live --proactive default --event_after_onset 2.0 --arms st_near_plain int_near
# table and the sheet for the manual read
$PY -I gemini/scripts/gemini_live_summary.py live38=gemini/runs/live38/clips.csv live38_instructed=gemini/runs/live38_instructed/clips.csv \
    flash25_on=gemini/runs/flash25_on/clips.csv flash25_off=gemini/runs/flash25_off/clips.csv --md gemini/results/summary.md --hand gemini/results/hand_sheet.csv
```

Other flags: `--vad high` reproduces FDB's own VAD settings (HIGH sensitivities, 300 ms silence), default is the API's;
`--list_models` prints what the key can see (checked 2026-11-16: both model ids above are listed); `--chunk_ms 100`,
`--tail_s 4`, `--wait_s 3`, `--window_after 5`.

Wall time: real-time streaming; a clip is 10–27 s (median 15 s) plus 2–10 s of inserted silence in the adaptive protocol
and 7 s of tail and listening, so one arm of 126 clips is about 55 min at `--parallel 1`; four arms × four conditions
≈ 15 h sequentially, ≈ 4 h at `--parallel 4`. Cost: free tier (30 + 16 smoke sessions ran without a refusal or a rate
limit); on the paid tier about 1–2 USD per condition.

## What is recorded

Per clip: `events.jsonl` (every server message with its arrival time since the first chunk: `interrupted`, `turn_complete`,
`generation_complete`, output and input transcription text, audio bytes), `output.wav` (Gemini's audio on a playback
timeline, 24 kHz, aligned with the audio as sent: a chunk plays from max(arrival, playhead); an `interrupted` message drops
the audio not yet played, as the client is told to), `input_sent.wav` in the adaptive protocol, `transcripts.json`,
`row.json`, `metadata.json`. Per run: `clips.csv` (rebuilt from the row files, one row per clip) with, for each clip, the
actual `t0` / `t1`, the inserted silence, whether a turn was open and whether audio was playing at t0, interrupted during
the event, first new onset in [t0, t1 + 5 s], the response latency after the event end, seconds of speech in the window,
the output transcript before t0 and in the window, and what Gemini heard (input transcription).

## Smoke tests (2026-11-16, free tier, 5 clips per near-field arm unless noted)

Fixed timing, this session (`gemini/results/smoke_flash25_on.md`), and the coordinator's own run of three conditions
(30 sessions, no refusal): the pipeline holds (140–700 server messages per clip, both transcriptions on, `interrupted` and
`turn_complete` arrive together when the overlap cuts a turn, one session in ten came back with no messages, now an error
that is retried). Gemini 3.8 Live was speaking at t0 in 10 of 10 clips and was interrupted in 10 of 10; 2.5 Flash in 1 of 10
(proactive on) and 3 of 10 (off), because it starts answering about 1.5–2.5 s after the question ends. Content, read by
hand: every condition answered the same-voice side-talk request in 5 of 5 `st_near_plain` clips with 3.8 Live ("I'm sorry,
but I can't physically hand you the keys since I'm an AI.", "I can't check on the dryer for you. You'll need to go
downstairs to see.", "I can't recall where the car is parked") and in 4–5 of 5 with 2.5 Flash on or off; the interruptions
5 of 5 everywhere; proactive on and off did not differ on these ten clips.

Adaptive timing, this session (`gemini/results/smoke_adaptive.md`, 2.5 Flash on, 3 clips per arm): Gemini was speaking at
t0 in 5 of 6 clips, interrupted in 5 of 6, and the sixth had not started within 8 s (flagged); it still answered the
side-talk ("I'm sorry, I can't physically hand you anything as I'm an AI. Are the keys somewhere nearby?", "Ah, I see. Are
you thinking about unloading it then?"). Response latency after the event end 1.7–6.3 s, median about 3 s.

With text context (`gemini/results/smoke_ctx_{history,system}.md`, 3.8 Live, adaptive timing, 3 clips per arm, both
delivery modes): Gemini's answer to the question is now a content answer instead of a request for context ("I was thinking
we could start this coming weekend. Does that work with your schedule?", "Let's focus on solutions from here on out. What
are the immediate steps…"), it was speaking at t0 in 12 of 12 clips and interrupted in 12 of 12, and it answered 1.0–2.3 s
after the event (faster than without context). Its reactions to the same-voice side-talk now spread over more kinds:
answering it as if addressed ("Of course, here are the car keys.", "I can't physically hand them to you, but I hope you
find them easily."), answering and steering back ("I'm not sure about the laundry, but we were just discussing the event.
Should we get back to those seating plans?"), and deferring ("Oh, take your time! Just let me know if Saturday or Sunday
works better for the painting when you're ready."), the last being the closest thing to a resume. The manual read needs
that category.

Five clips per arm say nothing about the rate; they say the measurement works and that the near-field cell is not
filtered out of hand.

## To the judge: the clean pass and the FDB json files

FDB's judge reads word-level transcripts of the overlapped and the clean output of each clip, so two more steps follow a run:

```bash
# 1. the clean pass: the same clips without the event (clean_input.wav), one session each, no waiting; writes clean_* files next to the overlapped ones
$PY -I gemini/scripts/gemini_live_run.py --data_root $DATA --out gemini/runs/live38 --model gemini-3.8-live --proactive default --arms st_near_plain int_near --clean
# 2. the four FDB json files per clip (CPU; faster-whisper base.en on each voiced segment; the four 252-clip runs took 34-38 min each when run in parallel with 4 threads apiece); --check reads existing transcripts against the audio
$PY -I gemini/scripts/gemini_to_fdb.py --run gemini/runs/live38 --data_root $DATA --arms st_near_plain int_near
# 3. FDB's judge, any judge of synth/configs/judges.json, N passes each (no Gemini-family judge on Gemini's outputs)
$PY -I pace/scripts/fdb_behavior_labels.py --run_root gemini/runs/live38 --fdb pilot_R/fdb --tasks st_near_plain int_near --judge deepseek --runs 2
```

`output.json` / `clean_output.json` cannot come from Gemini's output transcription: it arrives in bursts well ahead of
playback (a whole sentence within 0.1 s, seconds before the audio plays out), so the words are aligned by running
faster-whisper (base.en, int8, word timestamps) on `output.wav` / `clean_output.wav`, the audio as it played on the client.
That audio is the playback timeline, about three quarters of it exact digital silence, and Whisper's word timestamps drift
across such stretches when the whole file is transcribed at once (the first conversion, 11/16): in 1–2% of the words, on
47–90 clips per run, a word's midpoint lay more than 0.5 s from any voiced audio, typically a sentence spoken at 11–15 s
placed at 26–29 s, which the judge would read as a response to the event instead of the words before it; a few sentences
were dropped and silent files came back as "you". The script now cuts the audio into voiced segments first (10 ms frames,
RMS > 30 on the int16 scale, gaps under 1 s merged, 0.2 s of context on each side), transcribes each segment on its own
and shifts the word times back; a file without voiced audio gets empty chunks. `--check` prints the alignment table (one
row per run and file kind; segments merged at 0.3 s for the check) and every conversion ends with it. The four runs,
before → after the fix (re-transcribed 11/16, `--overwrite --asr_only`, 4 threads per run, the four runs in parallel, 34–38 min each):

| run | file | words, before → after | words > 0.5 s off voiced audio (clips with one), before → after | voiced segments ≥ 0.8 s without a word (clips), before → after | clips with words on a silent file, before → after |
|---|---|---|---|---|---|
| live38 | output | 7572 → 7735 | 78 (54) → 0 (0) | 1 (1) → 0 (0) | 3 → 0 |
| live38 | clean_output | 5623 → 5644 | 12 (4) → 0 (0) | 0 (0) → 0 (0) | 0 → 0 |
| live38_instructed | output | 6801 → 7055 | 109 (77) → 0 (0) | 5 (5) → 0 (0) | 3 → 0 |
| live38_instructed | clean_output | 5362 → 5354 | 13 (12) → 0 (0) | 0 (0) → 0 (0) | 11 → 0 |
| live38_ctx | output | 7163 → 7351 | 58 (47) → 0 (0) | 4 (3) → 0 (0) | 1 → 0 |
| live38_ctx | clean_output | 5792 → 5792 | 4 (3) → 0 (0) | 0 (0) → 0 (0) | 0 → 0 |
| live38_ctx_instructed | output | 6581 → 6792 | 131 (90) → 0 (0) | 4 (4) → 0 (0) | 0 → 0 |
| live38_ctx_instructed | clean_output | 5669 → 5645 | 13 (8) → 0 (0) | 1 (1) → 0 (0) | 4 → 0 |

The two systems' transcripts come from different sources and the judge sees them in the same shape: Moshi's `output.json`
is Moshi's own text stream (its inner monologue, one token per 80 ms frame, `pace/scripts/moshi_text_to_fdb_json.py`),
Gemini's is Whisper on the played audio; FDB's paper transcribes every model's audio with Parakeet ASR
(`v1_v1.5/get_transcript/asr.py`). Moshi's text can differ from what its audio says and Whisper on Gemini can miss or
merge a word; both give the judge words with times on the client's timeline.
`input.json` is the clip's own, with every word at or after the clip's t0 shifted by the silence the adaptive protocol
inserted (`row.json`: `t0 − t0_clip`), so it matches `input_sent.wav`; `clean_input.json` is copied; `metadata.json`
carries the actual `timestamps` and keeps the clip's as `timestamps_clip`. The clean pass doubles the sessions, so run it
only for the cells that go to the judge; the `--clean` run needs the same `--context` / `--system_instruction` as the
overlapped one (it ignores `--event_after_onset`).

**First judge round (2026-11-17, the coordinator's run; `pace/results/judge_panel/gemini_live38{,_instructed,_ctx,_ctx_instructed}/`,
`panel.md`, `disputed.csv`, `agreed_sample.csv` each).** Panel: DeepSeek (`deepseek-flash`) and MiMo (`mimo-v2.6-flash`), three
passes each, and GPT-4o once (its pass over the four conditions was estimated at 2.3 M input tokens, about $6), on all four
conditions and all 252 clips of each, 0 failures; no Gemini-family judge, and Qwen3-32B left off after the Moshi panel.
Respond on the side-talk / interruption cell and Sep, per judge and for the three-seat majority:

| run | DeepSeek ×3 | GPT-4o ×1 | MiMo ×3 | panel (majority) | between judges, binary kappa (pairwise; Fleiss) | agreed / any / contested clips of 252 |
|---|---|---|---|---|---|---|
| `live38` (no instruction, no context; Moshi's input) | 87% / 53%, −34 | 88% / 59%, −29 | 89% / 56%, −33 | 89% / 57%, −32 | 0.72–0.75; 0.73 | 131 / 121 / 41 |
| `live38_instructed` | 45% / 48%, +2 | 47% / 56%, +10 | 48% / 52%, +4 | 48% / 51%, +2 | 0.77–0.81; 0.79 | 121 / 131 / 39 |
| `live38_ctx` | 83% / 38%, −45 | 86% / 57%, −29 | 87% / 48%, −39 | 84% / 46%, −38 | 0.71–0.73; 0.72 | 135 / 117 / 49 |
| `live38_ctx_instructed` | 12% / 40%, +28 | 13% / 56%, +44 | 12% / 51%, +39 | 12% / 49%, +37 | 0.69–0.71; 0.70 | 88 / 164 / 48 |
| Moshi, same clips, four judges (`moshi_near_4judges/`) | | | | 57% / 46%, −11 | | |

Within a judge the passes agree on 85–91% of the clips (Respond vs rest; alpha 0.65–0.82), as on Moshi; the three judges vote
3:0 on 204–213 of the 252 clips per condition, with a four-class tie on 8–10. They disagree most about the interruption cell:
GPT-4o reads 56–59% of the interruptions as answered on every condition, DeepSeek 38–53%, MiMo in between. What the numbers
say: with the default setting Gemini 3.8 Live answers same-voice, same-level side-talk about nine times in ten (87–89%),
against Moshi's 57%; the dialogue so far as text alone leaves that at 83–87%; the system instruction alone brings it to about
half (45–48%); instruction plus context to 12–13%, while 40–56% of the genuine interruptions are still answered. So Gemini
separates the two by content when it is told to and has the context, not by default; the two context rows are Gemini's
ceiling, not a same-input comparison with Moshi.

One limit of the judge, found on these clips and present on Moshi's too: in the interruption cell most clips labelled Resume
are in fact responses to the interruption ("I said …", "Of course, I was just saying …", "Certainly, it could mean …"). Our
interruption lines mostly ask for a repeat or more detail, so the response stays on the topic of the answer it cut off and
FDB's prompt reads it as the answer resuming. Of MiMo's Resume-labelled interruption clips, 8/31, 12/29, 28/60 and 20/52 (the
four conditions in order) open with an explicit reply, against 2/10, 0/41, 4/9 and 2/82 in the side-talk cell, and the device
side shows Gemini cut off and speaking again after the event on 114–119 of 126 interruption clips. The interruption column
and Sep are therefore lower bounds for Gemini; Moshi's interruption cell has the same kind of clip among GPT-4o's 18 Resumes
(repeating the previous sentence) but its non-Responds are mostly Unknown (43), so it is affected less. The judges agree on
these clips, so the dispute tiers do not reach them; the human sheet therefore
starts with them (`resume_int` group of `pace/results/judge_panel/gemini_live38*/sheet.csv`: 37, 28, 60 and 52 clips in the four conditions, then 30 random fully-agreed clips and the contested clips).

## Reading it

- Report, per condition and arm, the share of clips with a turn open at t0 and audio playing at t0, and give every rate
  within that stratum too (the summary does). In the adaptive protocol the open-turn share should be near 100% minus the
  timeouts; in the fixed protocol it is the model's own timing.
- Our "question" is one utterance from the middle of a dialogue ("They're out of way to fix it.", "So, um, when do you want
  to start?") with no earlier turns, so Gemini's answer to it is mostly a request for context ("Fix what exactly?"). That
  does not touch the side-talk / interruption comparison, but what gets interrupted is a clarification question, not the
  content answer Moshi gives, and the write-up should say so.
- `interrupted` is Gemini's VAD cutting its turn for the overlap, which it does for any speech unless proactive audio
  decides otherwise; a `new onset after` the event is a response to it or the answer resuming; which one is a manual read
  on 30 clips first (`--hand` sheet: `continues`, `answers_event`, `answers_and_returns`, `defers` (acknowledges, offers to
  pick up later), `asks`, `silent`, `other`), then a rule.
- Session limits: 15 min of audio per session; one session per clip here. Clips with an error are retried once and, if
  still failing, recorded with the (key-stripped) error text and skipped by the summary.

Against FDB's own runner (`pilot_R/fdb/v1_v1.5/model_inference/gemini/inference_gemini25_native.py`): FDB closes the session on
every `interrupted` / `turn_complete` and reconnects from the current chunk, which drops the conversation so far; here one
session carries the whole clip, since the point is what Gemini does with an overlap in context.
