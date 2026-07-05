"""Test helpers for the M2 params round-trip: a direct JSON-Lines client for the
cubekit fallback admin socket, plus an xvfb app launcher with isolated XDG dirs.

Why a direct client and not ``cubectl``: the extracted ``cubectl`` connects over
its ``unix:`` scheme with a ``SOCK_SEQPACKET`` socket (the shape of the on-Pi
``/run/cube/ctl``), but cubekit's *fallback* admin socket is a ``SOCK_STREAM``
listener — so ``cubectl --host unix:<sock>`` fails with ``EPROTOTYPE`` (os error
91). Until that gap is closed, the tests speak the JSON-Lines protocol directly
over a stream socket. The wire shapes are cube-proto's (`Request`/`Response`,
tagged `ParamValue`), so this exercises the same server code path ``cubectl``
would.
"""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pv(type_, value):
    """A tagged cube-proto ``ParamValue`` wire object, e.g. ``pv("float", 2.5)``."""
    return {"type": type_, "value": value}


class AdminClient:
    """A one-shot-per-request JSON-Lines client over the fallback admin socket."""

    _counter = 0

    def __init__(self, path):
        self.path = str(path)

    def _next_id(self):
        AdminClient._counter += 1
        return AdminClient._counter

    def rpc(self, req, timeout=5.0):
        """Send one request object, return the decoded response object."""
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect(self.path)
            s.sendall((json.dumps(req) + "\n").encode())
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
        finally:
            s.close()
        return json.loads(buf.split(b"\n", 1)[0])

    # ── convenience verbs ────────────────────────────────────────────────────
    def get(self, app, key):
        return self.rpc({"cmd": "get", "id": self._next_id(), "app": app, "key": key})

    def get_all(self, app):
        return self.rpc({"cmd": "get-all", "id": self._next_id(), "app": app})

    def set(self, app, key, value):
        return self.rpc(
            {"cmd": "set", "id": self._next_id(), "app": app, "key": key, "value": value}
        )

    def describe(self, app):
        return self.rpc({"cmd": "describe", "id": self._next_id(), "app": app})

    def preset_save(self, app, name):
        return self.rpc(
            {"cmd": "preset.save", "id": self._next_id(), "app": app, "name": name}
        )

    def preset_list(self, app):
        return self.rpc({"cmd": "preset.list", "id": self._next_id(), "app": app})

    def preset_load(self, app, name):
        return self.rpc(
            {"cmd": "preset.load", "id": self._next_id(), "app": app, "name": name}
        )


def launch_app(script, app_name, tmp_path, *, max_frames=None, tap=None,
               run_dir=None, data_home=None):
    """Launch a ledcube app under xvfb with isolated ``XDG_RUNTIME_DIR`` (socket)
    and ``XDG_DATA_HOME`` (persisted config + presets). Returns ``(proc, sock)``.

    ``run_dir`` / ``data_home`` default to ``tmp_path/run`` and ``tmp_path/data``.
    A persistence test overrides ``run_dir`` on the restart (fresh socket dir)
    while keeping ``data_home`` shared (the persisted config lives there).
    """
    run = Path(run_dir) if run_dir is not None else tmp_path / "run"
    data = Path(data_home) if data_home is not None else tmp_path / "data"
    run.mkdir(exist_ok=True, parents=True)
    data.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ)
    env["XDG_RUNTIME_DIR"] = str(run)
    env["XDG_DATA_HOME"] = str(data)
    # Force the fallback backend regardless of the host environment.
    env.pop("CUBE_HOST", None)
    env.pop("CUBE_BACKEND", None)
    if max_frames is not None:
        env["LEDCUBE_MAX_FRAMES"] = str(max_frames)
    if tap is not None:
        env["LEDCUBE_FRAME_TAP"] = str(tap)
    proc = subprocess.Popen(
        ["xvfb-run", "-a", sys.executable, str(script)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    sock = run / "cubekit" / f"{app_name}.sock"
    return proc, sock


def wait_socket(sock, proc, timeout=30.0):
    """Block until the admin socket appears, the app dies, or the timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if Path(sock).exists():
            return True
        if proc.poll() is not None:
            _, err = proc.communicate()
            raise RuntimeError(
                f"app exited before binding its socket (rc={proc.returncode}):\n"
                f"{err.decode(errors='replace')}"
            )
        time.sleep(0.1)
    return False


def tap_checksums(tap):
    """The list of per-frame CRC hex strings logged so far (may be empty)."""
    p = Path(tap)
    if not p.exists():
        return []
    return [ln.split()[1] for ln in p.read_text().splitlines() if ln.strip()]


def wait_for_lines(tap, n, proc, timeout=20.0):
    """Block until the tap has at least ``n`` lines; return them."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        cks = tap_checksums(tap)
        if len(cks) >= n:
            return cks
        if proc.poll() is not None:
            raise RuntimeError(f"app exited early (rc={proc.returncode})")
        time.sleep(0.05)
    raise AssertionError(f"tap never reached {n} lines (have {len(tap_checksums(tap))})")


def terminate(proc):
    """Best-effort teardown of a launched app."""
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
