"""A classic sine-field plasma — the M1 exit criterion (ledcube-py-spec §10).

Everything is one vectorized numpy expression over the whole 384x64 strip; no
Python per-pixel loop. Run it with ``python examples/plasma.py`` (a dev window
opens via the fallback backend) or headless under xvfb for the e2e test.
"""

import numpy as np

import ledcube

app = ledcube.App(
    name="plasma",
    display_name="Plasma",
    version="0.1.0",
    category="animation",
    fps=60,
)

# Precompute the coordinate fields once (they never change frame to frame).
_H, _W = 64, 384
_ys, _xs = np.mgrid[0:_H, 0:_W].astype(np.float32)


@app.frame
def frame(f):
    t = f.elapsed
    # Three interfering sine fields → a smooth animated hue landscape.
    v = (
        np.sin(_xs * 0.06 + t * 1.7)
        + np.sin(_ys * 0.07 - t * 1.3)
        + np.sin((_xs + _ys) * 0.05 + t * 0.9)
    )  # (64, 384), range roughly [-3, 3]
    phase = v * (np.pi / 3.0)
    r = (np.sin(phase) * 0.5 + 0.5) * 255.0
    g = (np.sin(phase + 2.094) * 0.5 + 0.5) * 255.0
    b = (np.sin(phase + 4.188) * 0.5 + 0.5) * 255.0
    f.pixels[:] = np.stack((r, g, b), axis=-1).astype(np.uint8)


if __name__ == "__main__":
    app.run()
