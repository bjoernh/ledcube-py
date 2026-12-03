# ledcube-py

The **Python SDK for LED Cube 2.0** — go from idea to pixels in minutes. A thin
PyO3 binding over the [cubekit](https://github.com/bjoernh/cubekit) runtime:
Rust owns the loop, backends, pacing and the present path; Python supplies
callbacks and vectorized numpy frame composition.

> **Status:** `App` + params round-trip + the full v1 frame surface (input, IMU,
> text, batched 3D drawing, toasts), `ctx` blob persistence + `set_fps`, and the
> `topo` / `noise` / `Rng` / `FaceGrid` / `StepAccumulator` re-exports, on the
> fallback, `remote` and on-cube `local` backends. `python3-ledcube` is published
> in the LED Cube apt repository (arm64).

## Three backends, one `main.py`

cubekit's backend selection comes along for free — the same `main.py` runs in
all three places:

| Where it runs | Backend | What you need |
|---|---|---|
| Laptop, no cube | `fallback` (winit window) | build the extension from source (below) |
| Laptop, rendering on the real cube over LAN | `remote` | `CUBE_HOST=<admin-sock> CUBE_FRAME_HOST=<host:port> python main.py` |
| On the Pi, supervised by `cubed` | `local` | `sudo apt install python3-ledcube` (see below) |

## Quickstart (from a checkout)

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

### The frame surface

`@app.frame` receives one object `f`:

| Member | Type / behaviour |
|---|---|
| `f.pixels` | `np.ndarray`, `uint8`, shape `(64, 384, 3)` — a **zero-copy** view of the persistent RGB888 shadow buffer. The **same array object every frame** (`f.pixels[:] = …`); nothing clears it, so decay/trail effects work by construction. |
| `f.face(name)` | A `(64, 64, 3)` numpy view of one face's region of the shadow buffer (`name` ∈ `"front" "right" "back" "left" "top" "bottom"` or a `ledcube.Face`). A plain **stride slice** — writes land directly in `f.pixels` (see *Face mapping* below). |
| `f.put(face, x, y, color)` | Write one shadow pixel under a face position (out-of-range ignored). |
| `f.clear(color=(0,0,0))` | Fill the whole shadow buffer. |
| `f.text(face, s, xy=(x,y), color=(r,g,b), font="5x7", align="left")` | Queue mono text onto a face (`font` ∈ `4x6 5x7 6x10 10x20`, `align` ∈ `left center`). |
| `f.splat3(points, color, radius=1.0)` / `f.set3(points, color)` / `f.line3(a, b, color)` | Batched 3D world-space drawing — `points` is an `(N, 3)` float32 ndarray (a scalar `(x,y,z)` tuple / `(3,)` array is accepted for a single). **One FFI call** per invocation. |
| `f.toast(text, priority="normal")` | Enqueue a toast (`priority` ∈ `low normal high`). |
| `f.input` / `f.joystick(n)` | Player-0 / seat-`n` joystick (below). |
| `f.imu` | `.available: bool`, `.gravity: (3,) float32 ndarray`, `.up_face: str`, `.shake: float`. |
| `f.params` | Frozen per-frame snapshot; attribute access, typed per the schema. |
| `f.dt` / `f.dt_raw` / `f.elapsed` / `f.frame_index` | `float` seconds / `int`. |

**Joystick** (string- or `ledcube.Button`-keyed; an unknown name **raises**):
`pressed(b)`, `just_pressed(b)`, `just_released(b)`,
`dpad() -> "up"|"down"|"left"|"right"|None`, `axis("left_x") -> float`,
`.connected: bool`. Button names: `a b x y start select shoulder_l shoulder_r
trigger_l trigger_r stick_l stick_r dpad_up dpad_down dpad_left dpad_right
guide`. Axis names: `left_x left_y right_x right_y trigger_l trigger_r`.

`@app.init(ctx) -> state`, `@app.on_pause`, `@app.on_resume`, `@app.on_stop`
are recognized; `init`'s return value is threaded as the second argument to
hooks whose arity accepts it.

### `ctx` (init + lifecycle hooks)

| Member | Behaviour |
|---|---|
| `ctx.params` | Read/write the live parameter store (setup-time; same path as `cubectl set`). |
| `ctx.set_fps(fps)` | Retune the target frame rate (takes effect next frame). |
| `ctx.load_blob(name) -> bytes \| None` | Read a per-app persisted blob (`None` if absent). |
| `ctx.save_blob(name, data)` | Atomically persist a per-app blob (high scores, save-RAM). |

### Module re-exports

- `ledcube.topo` — `Face`, `FacePos`, `to_world(pos)`, `to_strip(pos)`,
  `step(pos, dir)` (surface-walking; crosses face edges, rotates heading).
- `ledcube.noise` — `value3(points)`, `fbm(points, octaves=, lacunarity=,
  gain=)`, **vectorized** over an `(N, 3)` ndarray (one FFI call; a single point
  returns a float).
- `ledcube.Rng` — SplitMix64: `next_u32/next_u64/range(n)/chance(p)/jitter()`.
- `ledcube.FaceGrid` — a `(6, 64, 64)` numpy-backed grid keyed by `(face, x, y)`.
- `ledcube.StepAccumulator` — fixed-step pacing: `drain(dt) -> int` step count.

### Layering (how the layers compose)

The RGB888 shadow buffer — `f.pixels`, `f.face(name)`, `f.put`, `f.clear` — is
the **base**. The Rust-side ops issued during the callback (`f.text`,
`f.splat3`, `f.line3`, `f.set3`) are **queued** and rendered onto the `Rgb565`
strip **after** the shadow→Rgb565 conversion, in call order — so they land *on
top* of whatever you composed in `f.pixels`. Toasts composite last, through
cubekit's own queue. A frame that fills `f.pixels` blue and calls `f.text`
shows the text over the fill, deterministically.

### Face mapping

The strip stores each face **upright** with no per-face rotation
(`topo::to_strip` is a pure translation), so `f.face(name)` is a plain numpy
stride slice `f.pixels[:, band*64:(band+1)*64, :]` — no rot90/flip, no
copy-on-read. Writes through the view land directly in the shadow buffer.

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
cargo clippy                       # lints (kept clean)
maturin develop --release          # build the extension into the active venv
pytest                             # Python API + surface tests + xvfb runs
```

Two flagship examples ship as faithful ports of real apps:
`examples/bsod.py` (the Win98 blue screen on all six faces) and
`examples/snake.py` (surface-walking snake steered with the d-pad). Run either
with `python examples/<name>.py` (a dev window opens).

`cargo test` links the system libpython (the `extension-module` feature is off
by default); the wheel/deb build turns it on via `pyproject`'s
`[tool.maturin] features`. Point PyO3 at a specific interpreter with
`PYO3_PYTHON=/path/to/python` if needed.

## Installing on the cube

`python3-ledcube` is published in the LED Cube apt repository (arm64):

```sh
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://apt.64b.de/matrixserver.gpg | sudo gpg --dearmor -o /etc/apt/keyrings/apt-64b.gpg
echo "deb [signed-by=/etc/apt/keyrings/apt-64b.gpg] https://apt.64b.de stable main" \
  | sudo tee /etc/apt/sources.list.d/led-cube.list
sudo apt update && sudo apt install python3-ledcube
```

## Repository and license

The canonical repository is hosted on Forgejo (`git.64b.de`); the GitHub repository
<https://github.com/bjoernh/ledcube-py> mirrors `main` and tags. Licensed under the
[MIT License](LICENSE).
