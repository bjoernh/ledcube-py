"""End-to-end: run the plasma example under the fallback backend, headless.

Drives ``examples/plasma.py`` as a subprocess via ``xvfb-run`` with the frame
tap + max-frames test hooks, then asserts the loop paced ~300 frames at 60 fps
and produced distinct frames.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PLASMA = ROOT / "examples" / "plasma.py"
MAX_FRAMES = 300


@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="xvfb-run not installed")
def test_plasma_runs_300_frames_at_60fps(tmp_path):
    tap = tmp_path / "frames.tap"
    env = dict(os.environ)
    env["LEDCUBE_FRAME_TAP"] = str(tap)
    env["LEDCUBE_MAX_FRAMES"] = str(MAX_FRAMES)
    # Force the fallback backend regardless of the host environment.
    env.pop("CUBE_HOST", None)
    env.pop("CUBE_BACKEND", None)

    start = time.monotonic()
    proc = subprocess.run(
        ["xvfb-run", "-a", sys.executable, str(PLASMA)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    duration = time.monotonic() - start

    assert proc.returncode == 0, (
        f"exit={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    lines = [ln for ln in tap.read_text().splitlines() if ln.strip()]
    assert len(lines) == MAX_FRAMES, f"expected {MAX_FRAMES} tap lines, got {len(lines)}"

    # Every line is "<index> <8-hex-crc>", indices monotonic from 0.
    checksums = []
    for i, ln in enumerate(lines):
        idx_s, crc_s = ln.split()
        assert int(idx_s) == i, f"line {i}: index {idx_s}"
        assert len(crc_s) == 8
        checksums.append(crc_s)

    distinct = len(set(checksums))
    assert distinct >= 290, f"only {distinct} distinct frames (plasma should animate)"

    # 300 frames at 60 fps ≈ 5.0 s. Generous window for xvfb/CI startup noise.
    assert 4.0 < duration < 10.0, f"paced {duration:.2f}s, expected ~5s (60 fps)"
