#!/usr/bin/env python3
"""Runs the official Duplex-MPE CLI (github step-out/Duplex-MPE at de5b738, copied to $W/third_party/dmpe/Duplex-MPE_de5b738,
unmodified) under `python -I -B`, with silero-vad 6.2.1 (the version its pyproject pins and its score step checks) from
$W/third_party/dmpe/silero621 ahead of the venv's 6.2.3 (same silero_vad.jit, md5 cbd961c3...). Design 40.1 / 40.11.

Two runtime shims, neither touching the scheduler, the detector or any timing:
  1. the runner's `sf.write` of the assistant recording writes 16-bit FLAC (values clipped to [-1, 1]) instead of 32-bit float
     WAV, to keep the four runs inside the ICE quota (about 4x smaller); the file keeps the runner's name audio/<id>.wav and
     the report's assistant_audio_sha256 is of these bytes. The detector reads the float stream in memory before any write.
  2. `runner.scenario_seed` is wrapped to tell the Moshi adapter (dmpe_moshi_adapter.CURRENT) which scenario is starting,
     so its text log can be keyed by id. The seed it returns is unchanged.
Usage: python -I -B dmpe_run.py run --data DIR --model dmpe_moshi_adapter:factory --config CFG.json --out OUT
       python -I -B dmpe_run.py score --data DIR --report OUT/report.json --out OUT/scores.json
"""
import os
import sys
from pathlib import Path

W = Path(os.environ.get("W", str(Path.home() / "scratch/ece6256")))
sys.path[:0] = [str(W / "third_party/dmpe/silero621"), str(W / "third_party/dmpe/Duplex-MPE_de5b738"), str(Path(__file__).resolve().parent)]

import numpy as np            # noqa: E402
import soundfile as _sf       # noqa: E402
import silero_vad             # noqa: E402

print(f"[dmpe_run] silero_vad {getattr(silero_vad, '__version__', '?')} from {silero_vad.__file__}", flush=True)
if sys.argv[1:2] == ["run"]:
    from duplex_mpe import runner            # noqa: E402
    import dmpe_moshi_adapter                # noqa: E402

    class _SF:
        def __getattr__(self, k):
            return getattr(_sf, k)

        def write(self, file, data, samplerate, *a, **kw):
            kw.pop("format", None)
            kw.pop("subtype", None)
            return _sf.write(file, np.clip(np.asarray(data, np.float32), -1.0, 1.0), samplerate, format="FLAC", subtype="PCM_16")

    runner.sf = _SF()
    _seed = runner.scenario_seed

    def scenario_seed(sid, mapping=None):
        dmpe_moshi_adapter.CURRENT[0] = sid
        return _seed(sid, mapping)

    runner.scenario_seed = scenario_seed

from duplex_mpe.__main__ import main     # noqa: E402

main(sys.argv[1:])
