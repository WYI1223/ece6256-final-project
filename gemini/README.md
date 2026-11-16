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

Data: the test set archive `F:/Learn/ece6256finalproject/ice/data_synth_fdb_test_v0.tar` (1.4 GB; from the repo owner),
extracted into a folder of its own:

```bash
mkdir -p ~/fdb && tar --force-local -C ~/fdb -xf F:/Learn/ece6256finalproject/ice/data_synth_fdb_test_v0.tar   # Git Bash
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

`live38` is the main result (proactive audio as shipped); `live38_instructed` is the most favourable setting we can give it
(the docs say proactive audio can be narrowed with instructions), so if it still answers the side-talk the conclusion is
firm; the two 2.5 Flash runs are the on / off contrast on the one model where it is configurable.

## Run

```bash
PY=F:/Learn/ece6256finalproject/venv-gemini/Scripts/python.exe          # or your venv's python
DATA=F:/Learn/ece6256finalproject/data/data/synth/fdb_test_v0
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

Five clips per arm say nothing about the rate; they say the measurement works and that the near-field cell is not
filtered out of hand.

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
  on 30 clips first (`--hand` sheet: `continues`, `answers_event`, `asks`, `silent`, `other`), then a rule.
- Session limits: 15 min of audio per session; one session per clip here. Clips with an error are retried once and, if
  still failing, recorded with the (key-stripped) error text and skipped by the summary.

Against FDB's own runner (`pilot_R/fdb/v1_v1.5/model_inference/gemini/inference_gemini25_native.py`): FDB closes the session on
every `interrupted` / `turn_complete` and reconnects from the current chunk, which drops the conversation so far; here one
session carries the whole clip, since the point is what Gemini does with an overlap in context.
