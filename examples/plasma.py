"""A classic sine-field plasma — now with live params (ledcube-py-spec §4.4, M2).

Two parameters drive the look and both round-trip live via ``cubectl set`` /
the admin socket:

* ``speed`` (float, 0.1..5.0) scales time, so the field animates faster/slower.
* ``palette`` (enum: warm | cool | mono) swaps the RGB channel mix.

Everything is one vectorized numpy expression over the whole 384x64 strip; no
Python per-pixel loop. Run it with ``python examples/plasma.py`` (a dev window
opens via the fallback backend) or headless under xvfb for the e2e test.
"""

import numpy as np

import ledcube


class Params(ledcube.Params, schema_version=1):
    speed: float = ledcube.param(1.0, min=0.1, max=5.0)
    palette: str = ledcube.param("warm", choices=["warm", "cool", "mono"])


app = ledcube.App(
    name="plasma",
    display_name="Plasma",
    version="0.2.0",
    category="animation",
    fps=60,
    params=Params,
)

# Precompute the coordinate fields once (they never change frame to frame).
_H, _W = 64, 384
_ys, _xs = np.mgrid[0:_H, 0:_W].astype(np.float32)

# Per-palette phase offsets for the (r, g, b) channels. "warm" is the classic
# rainbow; "cool" rotates the hue; "mono" collapses all three onto one phase.
_PALETTES = {
    "warm": (0.0, 2.094, 4.188),
    "cool": (4.188, 0.0, 2.094),
    "mono": (0.0, 0.0, 0.0),
}


@app.frame
def frame(f):
    # `speed` scales elapsed time; `palette` picks the channel offsets.
    t = f.elapsed * f.params.speed
    r_off, g_off, b_off = _PALETTES[f.params.palette]

    v = (
        np.sin(_xs * 0.06 + t * 1.7)
        + np.sin(_ys * 0.07 - t * 1.3)
        + np.sin((_xs + _ys) * 0.05 + t * 0.9)
    )  # (64, 384), range roughly [-3, 3]
    phase = v * (np.pi / 3.0)
    r = (np.sin(phase + r_off) * 0.5 + 0.5) * 255.0
    g = (np.sin(phase + g_off) * 0.5 + 0.5) * 255.0
    b = (np.sin(phase + b_off) * 0.5 + 0.5) * 255.0
    f.pixels[:] = np.stack((r, g, b), axis=-1).astype(np.uint8)


if __name__ == "__main__":
    app.run()
