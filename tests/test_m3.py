"""M3 surface tests (ledcube-py-spec §4.2/§4.3): input/IMU/text/3D/toasts, blob
persistence, and the topo/noise/rng/FaceGrid re-exports.

Pure-Python checks run inline; anything that needs a running frame loop (input,
IMU, the queued draw ops, blob round-trip, the two example apps) runs a small
probe/example as a headless xvfb subprocess and asserts on its exit code / tap.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import ledcube
from ledcube import noise, topo

ROOT = Path(__file__).resolve().parent.parent
APPSRC = Path(__file__).resolve().parent / "appsrc"
EXAMPLES = ROOT / "examples"

needs_xvfb = pytest.mark.skipif(
    shutil.which("xvfb-run") is None, reason="xvfb-run not installed"
)


def _run_headless(script: Path, *, max_frames: int, tap: Path | None = None, env_extra=None):
    """Run a ledcube app headless under xvfb, bounded by LEDCUBE_MAX_FRAMES."""
    env = dict(os.environ)
    env["LEDCUBE_MAX_FRAMES"] = str(max_frames)
    env.pop("CUBE_HOST", None)
    env.pop("CUBE_BACKEND", None)
    env.pop("CUBE_FRAME_HOST", None)
    if tap is not None:
        env["LEDCUBE_FRAME_TAP"] = str(tap)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["xvfb-run", "-a", sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )


# ── pure-Python re-exports ────────────────────────────────────────────────────


def test_rng_pins_cubekit_vectors():
    # Seed 0 → the canonical SplitMix64(0) stream (pins the constants).
    r = ledcube.Rng(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF
    assert r.next_u64() == 0x6E789E6AA1B965F4
    # Other seeds match cubekit's rng unit test.
    r = ledcube.Rng(1)
    assert r.next_u64() == 0x910A2DEC89025CC1
    # next_u32 is the high half of a step.
    a = ledcube.Rng(0).next_u32()
    b = ledcube.Rng(0).next_u64()
    assert a == (b >> 32)
    # range(0)/range(1) are 0; chance saturates at the edges.
    assert ledcube.Rng(42).range(0) == 0
    assert ledcube.Rng(42).range(1) == 0
    assert ledcube.Rng(1).chance(1.0) is True
    assert ledcube.Rng(1).chance(0.0) is False


def test_noise_vectorized_determinism_and_shape():
    pts = np.array([[0.5, 0.5, 0.5], [1.3, -2.7, 4.1]], dtype=np.float32)
    v = noise.value3(pts)
    assert v.shape == (2,)
    assert v.dtype == np.float32
    # Deterministic (pure function of position).
    assert np.array_equal(v, noise.value3(pts))
    # Pins cubekit's golden value for (0.5, 0.5, 0.5).
    assert abs(float(v[0]) - 0.47870427) < 1e-6
    # A single point (tuple or (3,) array) returns a plain float.
    single = noise.value3((0.5, 0.5, 0.5))
    assert isinstance(single, float)
    assert abs(single - 0.47870427) < 1e-6
    # fbm is vectorized too, in [0, 1], and single octave == value3.
    fb = noise.fbm(pts, octaves=4)
    assert fb.shape == (2,)
    assert np.all((fb >= 0.0) & (fb <= 1.0))
    assert abs(noise.fbm((0.5, 0.5, 0.5), octaves=1) - single) < 1e-6


def test_topo_step_wraps_faces():
    # Stepping off the right edge of the front face lands on an adjacent face.
    pos = topo.FacePos("front", 63, 10)
    nxt, d = topo.step(pos, "right")
    assert nxt.face != "front"
    assert d in ("up", "down", "left", "right")
    # to_strip is the pure band translation (front is band 1 → x in 64..128).
    assert topo.to_strip(topo.FacePos("front", 0, 0)) == (64, 0)
    # Unknown names raise.
    with pytest.raises(ValueError):
        topo.step(topo.FacePos("front", 0, 0), "sideways")


def test_facegrid_idx_matches_cubekit():
    assert ledcube.FaceGrid.idx("front", 0, 0) == 0
    assert ledcube.FaceGrid.idx("top", 3, 5) == 4 * 4096 + 5 * 64 + 3
    assert ledcube.FaceGrid.idx("bottom", 63, 63) == 6 * 64 * 64 - 1
    g = ledcube.FaceGrid()
    g.set("right", 10, 20, 5)
    assert g.get("right", 10, 20) == 5
    assert g.get("right", 11, 20) == 0  # neighbour untouched
    g.fill(9)
    assert int(g.data.min()) == 9 and int(g.data.max()) == 9


def test_step_accumulator_drains():
    acc = ledcube.StepAccumulator(8.0)
    assert acc.drain(0.25) == 2  # 0.25s at 8 Hz = 2 steps
    # A long stall is capped (cubekit MAX_CATCHUP_STEPS = 8).
    assert acc.drain(10.0) == 8


# ── loop-dependent surface (xvfb subprocesses) ────────────────────────────────


@needs_xvfb
def test_input_and_imu_surface_shape():
    proc = _run_headless(APPSRC / "probe_input_imu.py", max_frames=1)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


@needs_xvfb
def test_blob_persistence_round_trip(tmp_path):
    proc = _run_headless(
        APPSRC / "probe_blob.py",
        max_frames=1,
        env_extra={"XDG_DATA_HOME": str(tmp_path)},
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


@needs_xvfb
def test_draw_ops_change_the_strip(tmp_path):
    tap = tmp_path / "draw.tap"
    proc = _run_headless(APPSRC / "draw_smoke.py", max_frames=5, tap=tap)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"

    crcs = {}
    for ln in tap.read_text().splitlines():
        if ln.strip():
            i, c = ln.split()
            crcs[int(i)] = c
    # Frame 0 is blank; each of frames 1–4 issues one draw op that must show up.
    assert crcs[1] != crcs[0], "f.text did not render"
    assert crcs[2] != crcs[0], "f.splat3 did not render"
    assert crcs[3] != crcs[0], "f.set3 did not render"
    assert crcs[4] != crcs[0], "f.line3 did not render"


@needs_xvfb
def test_bsod_runs_100_frames():
    proc = _run_headless(EXAMPLES / "bsod.py", max_frames=100)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


@needs_xvfb
def test_snake_runs_100_frames():
    # No input: the snake runs straight and wraps faces without error.
    proc = _run_headless(EXAMPLES / "snake.py", max_frames=100)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
