"""bsod — the Win98 blue screen on all six faces, in Python.

A faithful port of the shipped ``cube98`` BSOD app
(``LEDCube-App-BSOD/src/lib.rs``): every face shows the panel — an inverse-video
centred "Windows" header (a filled bar under blue header text), the multi-line
panic body, a live uptime line, and a blinking "to reboot" cursor.

The header bar is painted into the RGB888 shadow buffer (the base layer); the
glyphs go through ``f.text`` (the queued Rust-side text layer), so they land on
top of the bar — the inverse-video look, for free (ledcube-py-spec §6#3).
"""

import ledcube
from ledcube import topo

FACE = 64
BLUE = (0, 0, 168)       # the classic #0000A8 stop-screen field
GREY = (200, 202, 200)   # the inverse-video header bar
WHITE = (230, 230, 230)  # body / footer text

HEADER = "Windows"
PANIC = [
    "A fatal error",
    "has occurred in",
    "VXD VOXEL(06)",
    "0F00:CAFEF00D.",
    "Voxels lost. :(",
]


class Params(ledcube.Params, schema_version=1):
    brightness: float = ledcube.param(1.0, min=0.0, max=1.0)
    uptime_secs: int = ledcube.param(754, min=0, max=999_999)
    blink_hz: float = ledcube.param(1.5, min=0.1, max=10.0)


app = ledcube.App(
    name="bsod",
    display_name="BSOD",
    version="0.1.0",
    category="animation",
    fps=10,
    params=Params,
)


def _dim(c, b):
    return (int(c[0] * b), int(c[1] * b), int(c[2] * b))


@app.frame
def frame(f):
    p = f.params
    bg, bar, fg = _dim(BLUE, p.brightness), _dim(GREY, p.brightness), _dim(WHITE, p.brightness)
    blink_on = int(f.elapsed * p.blink_hz) % 2 == 0
    secs = p.uptime_secs
    uptime = f"Up {secs // 3600}:{secs % 3600 // 60:02d}:{secs % 60:02d}"
    bar_w = len(HEADER) * 4 + 6           # FONT_4X6 advance is 4px
    bar_x = (FACE - bar_w) // 2
    cursor = "to reboot _" if blink_on else "to reboot"

    for name in topo.FACES:
        face = f.face(name)
        face[:] = bg                                    # blue field (base)
        face[6:14, bar_x:bar_x + bar_w] = bar           # header bar (base)
        f.text(name, HEADER, xy=(0, 7), color=bg, font="4x6", align="center")
        for i, line in enumerate(PANIC):
            f.text(name, line, xy=(1, 18 + i * 6), color=fg, font="4x6")
        f.text(name, uptime, xy=(1, 44), color=fg, font="4x6")
        f.text(name, "Press any key", xy=(1, FACE - 13), color=fg, font="4x6")
        f.text(name, cursor, xy=(1, FACE - 7), color=fg, font="4x6")


if __name__ == "__main__":
    app.run()
