"""Fixture app exercising `ctx.params` (setup-time read/write, §4.3) and the
read-only per-frame `f.params` snapshot (§4.2). It self-checks and writes a
one-word verdict per assertion to the file named by ``LEDCUBE_VERDICT``, then
runs a couple of frames and exits via ``LEDCUBE_MAX_FRAMES``.
"""

import os

import ledcube


class Params(ledcube.Params, schema_version=1):
    level: int = ledcube.param(10, min=0, max=255)
    hue: str = ledcube.param("red", choices=["red", "green", "blue"])


app = ledcube.App(name="ctxcheck", fps=60, params=Params)

_VERDICT = open(os.environ["LEDCUBE_VERDICT"], "w")


def _check(name, ok):
    _VERDICT.write(f"{name}={'OK' if ok else 'FAIL'}\n")
    _VERDICT.flush()


@app.init
def init(ctx):
    # ctx.params reads the seeded default...
    _check("ctx_get_default", ctx.params.get("level") == 10)
    # ...and writes are validated/clamped by DynParams (999 -> 255).
    ctx.params.set("level", 999)
    _check("ctx_set_clamped", ctx.params.get("level") == 255)
    ctx.params.set("hue", "blue")
    _check("ctx_set_enum", ctx.params.get("hue") == "blue")
    # An unknown key raises.
    try:
        ctx.params.set("nope", 1)
        _check("ctx_set_unknown_raises", False)
    except Exception:
        _check("ctx_set_unknown_raises", True)
    return {"checked_frame": False}


@app.frame
def frame(f, state):
    if not state["checked_frame"]:
        # The setup-time writes are visible on the first frame's snapshot.
        _check("frame_sees_ctx_write", f.params.level == 255 and f.params.hue == "blue")
        # Typed attribute access.
        _check("frame_types", isinstance(f.params.level, int) and isinstance(f.params.hue, str))
        # The snapshot is read-only.
        try:
            f.params.level = 5
            _check("frame_readonly", False)
        except AttributeError:
            _check("frame_readonly", True)
        state["checked_frame"] = True
    f.pixels[:] = 0


if __name__ == "__main__":
    app.run()
