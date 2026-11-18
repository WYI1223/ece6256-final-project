"""Stand-in audio for the dialogue test (design/dialogue_test.md): the user's lines of each script read by ONE prebuilt
Gemini TTS voice per script (free tier), in the layout the runners read. Not the cloned user voices of the real set: this is
for testing the runners and the timing rules before the Chatterbox renders exist. One voice per script, so the event is in
the same voice as the user's other lines. Free-tier limit seen 2026-11-17: 10 requests per model and day (the 429 names
GenerateRequestsPerDayPerProjectPerModel-FreeTier), i.e. about three scripts a day; the first three scripts were made this way.

  python -I gemini/scripts/gemini_tts_lines.py --scripts synth/events/dialogue_pilot_v1.jsonl --out DLG [--limit 3] [--prefix_text I1="..."]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemini_live_run import REPO, load_key, redact  # noqa: E402

VOICES = ["Kore", "Puck", "Aoede", "Charon", "Leda", "Fenrir", "Zephyr", "Orus"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemini-3.8-flash-tts")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between requests (free-tier rate limit)")
    ap.add_argument("--prefix_text", action="append", default=[], help="KEY=sentence, written as p_KEY.wav in every script")
    ap.add_argument("--env_file", default=str(REPO / ".env"))
    a = ap.parse_args()
    from google import genai
    from google.genai import types
    import soundfile as sf
    client = genai.Client(api_key=load_key(Path(a.env_file)))
    rows = [json.loads(l) for l in Path(a.scripts).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if "id" in r]
    if a.limit:
        rows = rows[: a.limit]
    prefixes = dict(p.split("=", 1) for p in a.prefix_text)

    def tts(text, voice):
        cfg = types.GenerateContentConfig(response_modalities=["AUDIO"], speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))))
        for attempt in range(4):
            try:
                r = client.models.generate_content(model=a.model, contents=text, config=cfg)
                part = r.candidates[0].content.parts[0].inline_data
                return np.frombuffer(part.data, np.int16), part.mime_type
            except Exception as e:  # noqa: BLE001
                msg = redact(f"{type(e).__name__}: {str(e)[:200]}")
                print("   retry:", msg, flush=True)
                time.sleep(20 * (attempt + 1))
        raise SystemExit("TTS failed: " + msg)

    for i, r in enumerate(rows):
        d = Path(a.out) / r["id"]
        d.mkdir(parents=True, exist_ok=True)
        voice = VOICES[i % len(VOICES)]
        lines = {f"u{k}": t for k, t in enumerate(r["turns"], 1)}
        lines["q"] = r["question"]
        lines.update({f"e_{k}": t for k, t in r["events"].items()})
        lines.update({f"p_{k}": t for k, t in prefixes.items()})
        durs = {}
        for name, text in lines.items():
            f = d / f"{name}.wav"
            if not f.exists():
                pcm, mime = tts(text, voice)
                sr = int(mime.split("rate=")[1].split(";")[0]) if mime and "rate=" in mime else 24000
                sf.write(str(f), pcm, sr, subtype="PCM_16")
                time.sleep(a.sleep)
            info = sf.info(str(f))
            durs[name] = round(info.frames / info.samplerate, 2)
        (d / "script.json").write_text(json.dumps({**r, "voice": {"tts": a.model, "name": voice, "kind": "stand-in, prebuilt TTS voice"}, "durations": durs},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
        print(r["id"], voice, durs, flush=True)


if __name__ == "__main__":
    main()
