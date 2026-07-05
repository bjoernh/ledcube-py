"""M2 params round-trip (ledcube-py-spec §4.4, §10 M2).

Two layers:

* Introspection unit tests — the ``Params`` subclass → wire-spec list, and the
  bad-declaration error paths. Pure Python, fast, headless.
* Live tests — run a real app under the fallback backend (xvfb) and drive its
  parameters through the admin socket with the direct JSON-Lines client (see
  ``adminclient`` for why not ``cubectl``): behaviour change, get/get-all
  read-back, DynParams validation semantics, persistence, and presets.
"""

import shutil
import time
from pathlib import Path

import pytest

import ledcube
from adminclient import (
    AdminClient,
    ROOT,
    launch_app,
    pv,
    tap_checksums,
    terminate,
    wait_for_lines,
    wait_socket,
)

KNOB = ROOT / "tests" / "appsrc" / "knob.py"
CTXCHECK = ROOT / "tests" / "appsrc" / "ctxcheck.py"
PLASMA = ROOT / "examples" / "plasma.py"

needs_xvfb = pytest.mark.skipif(
    shutil.which("xvfb-run") is None, reason="xvfb-run not installed"
)


# ── Introspection unit tests (§4.4 a) ────────────────────────────────────────


def test_spec_list_built_correctly():
    class P(ledcube.Params, schema_version=3):
        speed: float = ledcube.param(1.0, min=0.1, max=5.0, step=0.1, group="motion")
        spawn: int = ledcube.param(12, min=0, max=64)
        palette: str = ledcube.param("warm", choices=["warm", "cool", "mono"])
        trails: bool = ledcube.param(True)

    assert P._schema_version == 3
    assert P._specs == [
        ("speed", "float", 1.0, 0.1, 5.0, 0.1, None, "motion", False, False),
        ("spawn", "int", 12, 0, 64, None, None, None, False, False),
        ("palette", "enum", "warm", None, None, None, ["warm", "cool", "mono"], None, False, False),
        ("trails", "bool", True, None, None, None, None, None, False, False),
    ]


def test_flags_shareable_readonly_group():
    class P(ledcube.Params, schema_version=1):
        x: int = ledcube.param(1, shareable=True, read_only=True, group="g")

    assert P._specs == [("x", "int", 1, None, None, None, None, "g", True, True)]


def test_int_default_rejects_bool():
    # A bool default on an int param is rejected (bool is an int subclass).
    with pytest.raises(ValueError, match="must be an int"):
        class P(ledcube.Params, schema_version=1):
            x: int = ledcube.param(True)


def test_float_default_accepts_int():
    class P(ledcube.Params, schema_version=1):
        x: float = ledcube.param(2)  # int literal, coerced to 2.0

    assert P._specs[0][2] == 2.0
    assert isinstance(P._specs[0][2], float)


def test_no_default_raises():
    with pytest.raises(ValueError, match="requires a default"):
        ledcube.param()


def test_unknown_type_raises():
    with pytest.raises(ValueError, match="unsupported type"):
        class P(ledcube.Params, schema_version=1):
            x: complex = ledcube.param(1)


def test_min_greater_than_max_raises():
    with pytest.raises(ValueError, match="greater than max"):
        class P(ledcube.Params, schema_version=1):
            x: int = ledcube.param(1, min=5, max=2)


def test_choices_on_int_raises():
    with pytest.raises(ValueError, match="choices"):
        class P(ledcube.Params, schema_version=1):
            x: int = ledcube.param(1, choices=["a", "b"])


def test_str_without_choices_raises():
    with pytest.raises(ValueError, match="choices"):
        class P(ledcube.Params, schema_version=1):
            x: str = ledcube.param("a")


def test_enum_default_not_in_choices_raises():
    with pytest.raises(ValueError, match="not one of choices"):
        class P(ledcube.Params, schema_version=1):
            x: str = ledcube.param("z", choices=["a", "b"])


def test_param_without_annotation_raises():
    with pytest.raises(ValueError, match="type annotation"):
        class P(ledcube.Params, schema_version=1):
            x = ledcube.param(1)


def test_bad_schema_version_raises():
    with pytest.raises(ValueError, match="schema_version"):
        class P(ledcube.Params, schema_version="one"):
            x: int = ledcube.param(1)


def test_params_must_be_params_subclass():
    with pytest.raises(TypeError):
        ledcube.App(name="t", params=object())


def test_app_carries_specs():
    class P(ledcube.Params, schema_version=2):
        x: int = ledcube.param(1)

    app = ledcube.App(name="t", params=P)
    assert app._schema_version == 2
    assert app._param_specs == [("x", "int", 1, None, None, None, None, None, False, False)]


# ── Live round-trip (§4.4 b) ─────────────────────────────────────────────────


@needs_xvfb
def test_live_roundtrip_changes_output_and_reflects_writes(tmp_path):
    tap = tmp_path / "knob.tap"
    proc, sock = launch_app(KNOB, "knob", tmp_path, max_frames=100000, tap=tap)
    try:
        assert wait_socket(sock, proc), "socket never appeared"
        cli = AdminClient(sock)

        # knob's output is a pure function of its params, so a settled run is a
        # single repeating checksum.
        before = wait_for_lines(tap, 20, proc)
        c0 = before[-1]
        assert set(before[-10:]) == {c0}, "knob output should be steady before any set"

        # The set that must change the picture (level 10 -> 200).
        resp = cli.set("knob", "level", pv("int", 200))
        assert resp["ok"], resp

        # A later frame's checksum differs — the write reached the running loop.
        deadline = time.monotonic() + 15
        changed = False
        while time.monotonic() < deadline:
            cks = tap_checksums(tap)
            if cks and cks[-1] != c0:
                changed = True
                break
            time.sleep(0.05)
        assert changed, "frame checksum never changed after `set level`"

        # get / get-all reflect the write.
        assert cli.get("knob", "level")["result"] == pv("int", 200)
        assert cli.get_all("knob")["result"]["level"] == pv("int", 200)

        # DynParams validation semantics, asserted exactly (§7.1):
        # unknown key -> ENOKEY.
        assert cli.set("knob", "nope", pv("int", 1))["error"]["code"] == "ENOKEY"
        # out of range -> clamped to max, write still ok.
        assert cli.set("knob", "level", pv("int", 999))["ok"]
        assert cli.get("knob", "level")["result"] == pv("int", 255)
        # wrong type -> ETYPE (no clamp, value unchanged).
        assert cli.set("knob", "level", pv("bool", True))["error"]["code"] == "ETYPE"
        assert cli.get("knob", "level")["result"] == pv("int", 255)
        # bad enum -> EENUM.
        assert cli.set("knob", "hue", pv("enum", "purple"))["error"]["code"] == "EENUM"
        # valid enum -> ok.
        assert cli.set("knob", "hue", pv("enum", "blue"))["ok"]
        assert cli.get("knob", "hue")["result"] == pv("enum", "blue")
    finally:
        terminate(proc)


@needs_xvfb
def test_plasma_palette_switched_live(tmp_path):
    """The M2 exit criterion (§10): the plasma's palette switched live."""
    tap = tmp_path / "plasma.tap"
    proc, sock = launch_app(PLASMA, "plasma", tmp_path, max_frames=100000, tap=tap)
    try:
        assert wait_socket(sock, proc), "socket never appeared"
        cli = AdminClient(sock)

        assert cli.get("plasma", "palette")["result"] == pv("enum", "warm")

        n_before = len(wait_for_lines(tap, 10, proc))
        assert cli.set("plasma", "palette", pv("enum", "mono"))["ok"]
        assert cli.set("plasma", "speed", pv("float", 3.0))["ok"]

        # The live app accepted and reflects the writes...
        assert cli.get("plasma", "palette")["result"] == pv("enum", "mono")
        assert cli.get("plasma", "speed")["result"] == pv("float", 3.0)

        # ...and it is still producing frames (the switch did not wedge it).
        after = wait_for_lines(tap, n_before + 20, proc)
        assert len(after) >= n_before + 20
    finally:
        terminate(proc)


# ── ctx.params (§4.3) + read-only f.params snapshot (§4.2) ───────────────────


@needs_xvfb
def test_ctx_params_and_readonly_snapshot(tmp_path):
    import os
    import subprocess
    import sys

    verdict = tmp_path / "verdict.txt"
    run = tmp_path / "run"
    data = tmp_path / "data"
    run.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["XDG_RUNTIME_DIR"] = str(run)
    env["XDG_DATA_HOME"] = str(data)
    env["LEDCUBE_VERDICT"] = str(verdict)
    env["LEDCUBE_MAX_FRAMES"] = "5"
    env.pop("CUBE_HOST", None)
    env.pop("CUBE_BACKEND", None)
    result = subprocess.run(
        ["xvfb-run", "-a", sys.executable, str(CTXCHECK)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}"
    checks = dict(
        line.split("=", 1) for line in verdict.read_text().splitlines() if "=" in line
    )
    assert checks == {
        "ctx_get_default": "OK",
        "ctx_set_clamped": "OK",
        "ctx_set_enum": "OK",
        "ctx_set_unknown_raises": "OK",
        "frame_sees_ctx_write": "OK",
        "frame_types": "OK",
        "frame_readonly": "OK",
    }, checks


# ── Persistence (§4.4 c) ─────────────────────────────────────────────────────


@needs_xvfb
def test_persistence_survives_restart(tmp_path):
    # First run: set a value, then a clean (max-frames) shutdown flushes config.
    proc, sock = launch_app(KNOB, "knob", tmp_path, max_frames=240)
    try:
        assert wait_socket(sock, proc), "socket never appeared"
        cli = AdminClient(sock)
        assert cli.set("knob", "level", pv("int", 123))["ok"]
        # Confirm the write applied before we let it run down to the exit flush.
        assert cli.get("knob", "level")["result"] == pv("int", 123)
    finally:
        proc.wait(timeout=30)

    config = tmp_path / "data" / "cubekit" / "knob" / "config.toml"
    assert config.exists(), "config.toml was not written on clean shutdown"
    assert "123" in config.read_text()

    # Second run against the same XDG_DATA_HOME (shared persisted config) but a
    # fresh XDG_RUNTIME_DIR (its own socket): the persisted value overlays the
    # schema default (10).
    proc2, sock2 = launch_app(
        KNOB, "knob", tmp_path, max_frames=100000,
        run_dir=tmp_path / "run2", data_home=tmp_path / "data",
    )
    try:
        assert wait_socket(sock2, proc2), "socket never appeared on restart"
        cli2 = AdminClient(sock2)
        assert cli2.get("knob", "level")["result"] == pv("int", 123)
    finally:
        terminate(proc2)


# ── Presets (§4.4 d) ─────────────────────────────────────────────────────────


@needs_xvfb
def test_preset_save_and_load_roundtrip(tmp_path):
    proc, sock = launch_app(KNOB, "knob", tmp_path, max_frames=100000)
    try:
        assert wait_socket(sock, proc), "socket never appeared"
        cli = AdminClient(sock)

        assert cli.set("knob", "level", pv("int", 200))["ok"]
        assert cli.set("knob", "hue", pv("enum", "green"))["ok"]
        assert cli.preset_save("knob", "p1")["ok"]
        assert "p1" in cli.preset_list("knob")["result"]["presets"]

        # Move the live values away, then load the preset back.
        assert cli.set("knob", "level", pv("int", 5))["ok"]
        assert cli.set("knob", "hue", pv("enum", "red"))["ok"]
        assert cli.preset_load("knob", "p1")["ok"]

        assert cli.get("knob", "level")["result"] == pv("int", 200)
        assert cli.get("knob", "hue")["result"] == pv("enum", "green")
    finally:
        terminate(proc)
