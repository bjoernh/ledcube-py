"""Probe app: ctx.load_blob / ctx.save_blob round-trip + ctx.set_fps smoke.

Runs one frame; the round-trip assertions live in ``init``. Point XDG_DATA_HOME
at a tmp dir so it writes nowhere real.
"""

import ledcube

app = ledcube.App(name="probe_blob", fps=30)


@app.init
def init(ctx):
    assert ctx.load_blob("save") is None, "missing blob must be None"
    ctx.save_blob("save", b"hello cube")
    got = ctx.load_blob("save")
    assert got == b"hello cube", got
    # Empty blob round-trips as b"" (present, not None).
    ctx.save_blob("empty", b"")
    assert ctx.load_blob("empty") == b""
    ctx.set_fps(20)  # smoke: must not crash
    return None


@app.frame
def frame(f):
    pass


if __name__ == "__main__":
    app.run()
