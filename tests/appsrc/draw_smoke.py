"""Probe app: prove each queued Rust-side draw op actually lands on the strip.

Frame 0 leaves the strip black; frames 1–4 each issue one draw op (text, splat3,
set3, line3). With LEDCUBE_FRAME_TAP the per-frame CRC of the presented strip is
logged, so the pytest wrapper can assert each drawn frame differs from the blank
frame 0 — i.e. the op rendered.
"""

import numpy as np

import ledcube

app = ledcube.App(name="draw_smoke", fps=30)

# A world point on the front face (z = +32), near its centre.
FRONT = np.array([[0.0, 0.0, 32.0]], dtype=np.float32)


@app.frame
def frame(f):
    f.clear((0, 0, 0))
    i = f.frame_index
    if i == 1:
        f.text("front", "HI", xy=(2, 2), color=(255, 255, 255))
    elif i == 2:
        f.splat3(FRONT, color=(255, 0, 0), radius=1.0)
    elif i == 3:
        f.set3((0.0, 0.0, 32.0), color=(0, 255, 0))
    elif i == 4:
        f.line3((0.0, 0.0, 32.0), (10.0, 0.0, 32.0), color=(0, 0, 255))


if __name__ == "__main__":
    app.run()
