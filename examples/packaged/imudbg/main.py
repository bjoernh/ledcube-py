"""imudbg — face-mapping test pattern + IMU gravity logging.

Each canvas face band gets a distinct color, its topo face NAME as text, an
arrow pointing toward the band's y=0 edge ("band up"), and a red dot in the
band's (0,0) corner. Holding the physical cube and reading which name appears
on which physical panel (and how it is rotated) gives the complete
canvas-band -> physical-panel mapping, including in-plane rotations.

Also logs raw + corrected IMU gravity at ~3 Hz like before.
"""
from __future__ import annotations
import sys
import numpy as np
import ledcube
from ledcube import topo

FACES = topo.FACES
FACE_INDEX = {n: i for i, n in enumerate(FACES)}

COLORS = {
    "front": (60, 0, 0),
    "right": (60, 30, 0),
    "back": (60, 60, 0),
    "left": (0, 60, 0),
    "top": (0, 0, 70),
    "bottom": (50, 0, 60),
}

_A = 1.0 / np.sqrt(2.0)
CORRECT = np.array([
    [-_A,  0.0, -_A],
    [0.0, -1.0, 0.0],
    [-_A,  0.0,  _A],
])

app = ledcube.App(
    name="imudbg", display_name="IMU Debug", version="0.2.0",
    category="info", fps=30,
    requires=ledcube.Requires(sensors=["imu"]),
)


@app.init
def init(ctx):
    return {"n": 0}


@app.frame
def frame(f, state):
    state["n"] += 1
    for face in FACES:
        sx = topo.to_strip(topo.FacePos(face, 0, 0))[0]
        band = f.pixels[:, sx:sx + 64]
        band[:, :] = COLORS[face]
        # arrow toward the band's y=0 edge ("band up"): shaft + head
        band[8:28, 31:33] = (255, 255, 255)
        for k in range(6):
            band[8 + k, 31 - k] = (255, 255, 255)
            band[8 + k, 32 + k] = (255, 255, 255)
        # red 5x5 dot at the band origin (0,0)
        band[0:5, 0:5] = (255, 0, 0)
        f.text(face, face.upper(), (14, 36), (255, 255, 255), font="4x6")

    if state["n"] % 10 == 0 and f.imu.available:
        raw = np.asarray(f.imu.gravity, dtype=np.float64)
        g = CORRECT @ raw
        sys.stderr.write(
            f"IMUDBG raw=({raw[0]:+.2f},{raw[1]:+.2f},{raw[2]:+.2f}) "
            f"cor=({g[0]:+.2f},{g[1]:+.2f},{g[2]:+.2f}) sdk_up={f.imu.up_face}\n"
        )
        sys.stderr.flush()


if __name__ == "__main__":
    app.run()
