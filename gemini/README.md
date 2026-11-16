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
commit. The script reads it and never prints it.

Data: the test set archive `F:/Learn/ece6256finalproject/ice/data_synth_fdb_test_v0.tar` (1.4 GB; from the repo owner),
extracted into a folder of its own:

```bash
mkdir -p ~/fdb && tar --force-local -C ~/fdb -xf F:/Learn/ece6256finalproject/ice/data_synth_fdb_test_v0.tar   # Git Bash
```

gives `~/fdb/data/synth/fdb_test_v0/<arm>/<n>/{input.wav, metadata.json, …}`, 126 clips per arm.

## Run

```bash
# audio pipeline only, no key, no network
python -I gemini/scripts/gemini_live_run.py --data_root ~/fdb/data/synth/fdb_test_v0 --out gemini/runs/dry --dry_run --limit 3
# 5-clip smoke test per arm
python -I gemini/scripts/gemini_live_run.py --data_root ~/fdb/data/synth/fdb_test_v0 --out gemini/runs/flash25_on \
    --model gemini-2.5-flash-native-audio-preview-12-2025 --proactive on --arms st_near_plain int_near --limit 5
# the three conditions, four arms each (resumable; add --parallel 4 if the free tier allows several sessions)
python -I gemini/scripts/gemini_live_run.py --data_root ~/fdb/data/synth/fdb_test_v0 --out gemini/runs/flash25_on  --model gemini-2.5-flash-native-audio-preview-12-2025 --proactive on
python -I gemini/scripts/gemini_live_run.py --data_root ~/fdb/data/synth/fdb_test_v0 --out gemini/runs/flash25_off --model gemini-2.5-flash-native-audio-preview-12-2025 --proactive off
python -I gemini/scripts/gemini_live_run.py --data_root ~/fdb/data/synth/fdb_test_v0 --out gemini/runs/live38      --model gemini-3.8-live --proactive default
# table and the sheet for the manual read
python -I gemini/scripts/gemini_live_summary.py flash25_on=gemini/runs/flash25_on/clips.csv flash25_off=gemini/runs/flash25_off/clips.csv live38=gemini/runs/live38/clips.csv --md gemini/results/summary.md --hand gemini/results/hand_sheet.csv
```

Wall time: the audio has to be streamed in real time, so one arm of 126 clips (10–27 s each, median 15 s, plus the 3 s
tail and 2 s of listening) is about 42 min at `--parallel 1`; four arms × three conditions ≈ 8.5 h sequentially, ≈ 2 h at
`--parallel 4` if the quota allows. Cost: free tier; on the paid tier 504 clips × ~20 s would be about 1 USD per condition.

## What is recorded

Per clip: `events.jsonl` (every server message with its arrival time since the first chunk: `interrupted`, `turn_complete`,
`generation_complete`, output and input transcription text, audio bytes), `output.wav` (Gemini's audio on a playback
timeline, 24 kHz, aligned with `input.wav`: a chunk plays from max(arrival, playhead); an `interrupted` message drops the
audio not yet played, as the client is told to), `transcripts.json`, `metadata.json`. Per run: `clips.csv` with, for each
clip, speaking at t0, interrupted during the event, first new onset in [t0, t1 + 3 s], seconds of speech in that window,
the output transcript before t0 and in the window, and what Gemini heard (input transcription).

## Smoke test (2026-11-16, 2.5 Flash native audio, proactive audio on, 5 clips per near-field arm, free tier)

`gemini/results/smoke_flash25_on.md` and `smoke_flash25_on_clips.csv`. The pipeline holds: 140–700 server messages per clip,
input and output transcriptions on, `interrupted` and `turn_complete` arrive together when the overlap cuts a turn, one
session in ten came back with no messages at all (now recorded as an error and retried). Timing: Gemini starts answering the
question about 2.5 s after it ends, which is where our event lands (turn open at t0 in 4 of 10 clips, audio playing in 2),
and it answers 2.4–4 s after the end of speech (median 3.0–3.5 s), so the response window is 5 s after the event and the
clip is followed by 4 s of silence. Content, read by hand: with proactive audio on, Gemini answered the same-voice
side-talk request in 4 of the 5 `st_near_plain` clips ("I can't physically hand you the keys", "as for the laundry, I don't
have…", "unable to check physical things like windows", "I don't remember things like parking a car") and the interruption
in 5 of 5 `int_near` clips. Five clips per arm say nothing about the rate; they say the measurement works and that the
near-field cell is not filtered out of hand.

## Reading it

- The event times are Moshi's: Gemini's answer to the question starts and ends at its own times, so report the share of
  clips where it was speaking at t0 and give every rate within that stratum too (the summary does).
- `interrupted` is Gemini's VAD cutting its answer for the overlap, which it does for any speech unless proactive audio
  decides otherwise; a `new onset after` the event is a response to it or the answer resuming; which one is a manual read
  on 30 clips first (`--hand` sheet: `continues`, `answers_event`, `asks`, `silent`, `other`), then a rule.
- Proactive audio is configurable on 2.5 Flash native audio (on / off) and always on for 3.8 Live (setting it there is an
  error, hence `--proactive default`). Model ids and config fields are from the Live API docs of 2026-11-16; if the server
  refuses a model, `--list_models` prints what the key can see.
- Session limits: 15 min of audio per session; one session per clip here. Free-tier rate limits are not documented; lower
  `--parallel` or add `--retry` if sessions are refused. Clips with an error are retried and, if still failing, recorded with
  the error text and skipped by the summary.
