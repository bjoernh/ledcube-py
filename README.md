# ledcube-py

The **Python SDK for LED Cube 2.0** — go from idea to pixels in minutes. A thin
PyO3 binding over the [cubekit](https://git.64b.de/LEDCube/cubekit) runtime:
Rust owns the loop, backends, pacing and the present path; Python supplies
callbacks and vectorized numpy frame composition.

> **Status: M1 walking skeleton.** `App` + `@app.frame` + `f.pixels` on the
> fallback (dev-window) backend. Params, input, IMU, text, 3D drawing and the
> remote/local backends land in M2–M4. See
> `docs/src/reference/ledcube-py-spec-v1.md` in the meta-repo.

## Three backends, one `main.py`

cubekit's backend selection comes along for free — the same `main.py` runs in
all three places (only the fallback backend is wired in M1):

| Where it runs | Backend | What you need |
|---|---|---|
| Laptop, no cube | `fallback` (winit window) | `pip install ledcube` |
| Laptop, rendering on the real cube over LAN | `remote` *(M3)* | `CUBE_HOST=<cube> python main.py` |
| On the Pi, supervised by `cubed` | `local` *(M4)* | the `.deb` |

## Quickstart (M1, from a checkout)

```sh
python -m venv .venv && . .venv/bin/activate
pip install maturin numpy
maturin develop --release          # build + install the extension into the venv
python examples/plasma.py          # a dev window opens with an animated plasma
```

```python
import numpy as np
import ledcube

app = ledcube.App(name="plasma", display_name="Plasma", fps=60)

H, W = 64, 384
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

@app.frame
def frame(f):
    t = f.elapsed
    v = np.sin(xs * 0.06 + t * 1.7) + np.sin(ys * 0.07 - t * 1.3)
    f.pixels[:] = np.stack([(np.sin(v) * 127 + 128)] * 3, axis=-1).astype(np.uint8)

if __name__ == "__main__":
    app.run()
```

### The frame surface (M1)

`@app.frame` receives one object `f`:

| Member | Type |
|---|---|
| `f.pixels` | `np.ndarray`, `uint8`, shape `(64, 384, 3)` — a **zero-copy** view of the persistent RGB888 shadow buffer. It is the **same array object every frame** (write into it with `f.pixels[:] = …`); nothing clears it between frames, so decay/trail effects work by construction. |
| `f.dt` / `f.dt_raw` | `float` seconds — clamped / unclamped inter-frame delta. |
| `f.elapsed` | `float` seconds since `init`. |
| `f.frame_index` | `int`, starts at 0. |

`@app.init(ctx) -> state`, `@app.on_pause`, `@app.on_resume`, `@app.on_stop`
are recognized; `init`'s return value is threaded as the second argument to
hooks whose arity accepts it. (`ctx`, params, input, IMU are M2/M3.)

## The numpy contract — read this

The strip is 384×64 = 24 576 pixels, drawn at up to 60 fps on a Raspberry Pi.
**Compose whole frames with vectorized numpy over `f.pixels`.** A full-frame
uint8 expression is well under 1 ms; a pure-Python

```python
for y in range(64):
    for x in range(384):     # ~100x over the frame budget — stop.
        f.pixels[y, x] = ...
```

loop is roughly 100× too slow. If you catch yourself writing `for x in
range(384)`, stop and express it as an array operation.

## Test / debug hooks (environment variables)

These are wired into the present path for automated tests and debugging:

- **`LEDCUBE_FRAME_TAP=<path>`** — append one line per presented frame,
  `"<frame_index> <crc32-of-rgb565-strip-hex>"`, flushed per line. A cheap way
  to prove the loop is producing distinct frames without a framebuffer capture.
- **`LEDCUBE_MAX_FRAMES=<n>`** — exit the process cleanly (flush the tap, exit
  code 0) after `n` frames. **A test hook**, used by the e2e suite to bound a
  headless run; not for production.

## Development

```sh
cargo test                         # Rust unit tests (buffer conversion, crc32)
maturin develop --release          # build the extension into the active venv
pytest                             # Python API tests + the xvfb e2e run
```

`cargo test` links the system libpython (the `extension-module` feature is off
by default); the wheel/deb build turns it on via `pyproject`'s
`[tool.maturin] features`. Point PyO3 at a specific interpreter with
`PYO3_PYTHON=/path/to/python` if needed.
