"""A deterministic test app: the whole strip is a solid colour that is a pure
function of the parameters (no time dependence), so its per-frame CRC is constant
until a parameter is written. That makes the params round-trip observable through
the frame tap: a `set` flips every subsequent frame's checksum.

Not an example — a fixture for tests/test_params.py.
"""

import ledcube


class Params(ledcube.Params, schema_version=1):
    level: int = ledcube.param(10, min=0, max=255)
    hue: str = ledcube.param("red", choices=["red", "green", "blue"])


app = ledcube.App(
    name="knob",
    display_name="Knob",
    version="0.1.0",
    category="animation",
    fps=60,
    params=Params,
)

_CHANNEL = {"red": 0, "green": 1, "blue": 2}


@app.frame
def frame(f):
    f.pixels[:] = 0
    f.pixels[:, :, _CHANNEL[f.params.hue]] = f.params.level


if __name__ == "__main__":
    app.run()
