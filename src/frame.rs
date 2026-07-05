//! The per-frame surface `f` handed to `@app.frame` (ledcube-py-spec §4.2).
//!
//! # Layering (§6#3)
//!
//! The RGB888 shadow buffer — `f.pixels`, `f.face(name)`, `f.put`, `f.clear` — is
//! the **base**: those verbs write numpy directly. The Rust-side drawing ops
//! (`f.text`, `f.splat3`, `f.line3`, `f.set3`) are **queued** in call order and,
//! after the shadow buffer is converted to the `Rgb565` strip, replayed on top by
//! [`crate::pyapp`]. Toasts (`f.toast`) composite last, through cubekit's own
//! queue. So a frame that both fills `f.pixels` and calls `f.text` shows the text
//! over the fill, deterministically.

use std::cell::RefCell;

use embedded_graphics::pixelcolor::Rgb565;
use glam::Vec3;
use numpy::{PyArray3, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PySlice;

use cubekit::render::{Font, Toast};
use cubekit::topo::{self, Face, FacePos};

use crate::convert::{parse_color, parse_point, parse_points, resolve_face, resolve_font, resolve_priority};
use crate::imuview::PyImu;
use crate::joystick::PyJoystick;
use crate::pyparams::PyFrameParams;

/// One queued Rust-side drawing op (§6#3), replayed onto the strip after the
/// shadow→Rgb565 conversion in call order.
pub enum DrawCmd {
    /// `f.text` — mono text onto a face view (left-aligned at `(x, y)` or centred
    /// on `y`).
    Text {
        face: Face,
        s: String,
        x: i32,
        y: i32,
        color: Rgb565,
        font: Font,
        center: bool,
    },
    /// `f.splat3` — one energy-preserving bilinear splat per point.
    Splat3 { points: Vec<Vec3>, color: Rgb565, radius: f32 },
    /// `f.set3` — overwrite the nearest surface pixel per point.
    Set3 { points: Vec<Vec3>, color: Rgb565 },
    /// `f.line3` — a rasterized surface line between two world points.
    Line3 { a: Vec3, b: Vec3, color: Rgb565 },
}

/// The per-frame object passed to the Python `frame` callback (§4.2). `pixels` is
/// the persistent RGB888 shadow buffer — the same numpy array every frame.
///
/// `unsendable`: it holds `RefCell` draw queues and is only ever touched on the
/// loop thread that owns the GIL for the callback, never shared across threads.
#[pyclass(name = "Frame", unsendable)]
pub struct PyFrame {
    /// Zero-copy `uint8` view, shape `(64, 384, 3)`, of the shadow buffer.
    #[pyo3(get)]
    pixels: Py<PyArray3<u8>>,
    /// Clamped inter-frame delta, seconds.
    #[pyo3(get)]
    dt: f64,
    /// Unclamped inter-frame delta, seconds.
    #[pyo3(get)]
    dt_raw: f64,
    /// Seconds since `init`.
    #[pyo3(get)]
    elapsed: f64,
    /// Frame counter since `init` (starts at 0).
    #[pyo3(get)]
    frame_index: u64,
    /// Frozen per-frame parameter snapshot (`f.params.speed`).
    #[pyo3(get)]
    params: Py<PyFrameParams>,
    /// The IMU accessor for this frame (`f.imu`).
    #[pyo3(get)]
    imu: Py<PyImu>,
    /// Per-player joystick snapshots (slot 0 = `f.input`).
    players: Vec<Py<PyJoystick>>,
    /// The Rust-side draw queue (drained by [`crate::pyapp`] after the callback).
    pub(crate) queue: RefCell<Vec<DrawCmd>>,
    /// Toasts enqueued this frame (pushed onto cubekit's queue after the callback).
    pub(crate) toasts: RefCell<Vec<Toast>>,
}

impl PyFrame {
    /// Build the frame object. `players` must hold exactly the per-player
    /// snapshots (slot 0 is `f.input`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pixels: Py<PyArray3<u8>>,
        dt: f64,
        dt_raw: f64,
        elapsed: f64,
        frame_index: u64,
        params: Py<PyFrameParams>,
        imu: Py<PyImu>,
        players: Vec<Py<PyJoystick>>,
    ) -> Self {
        Self {
            pixels,
            dt,
            dt_raw,
            elapsed,
            frame_index,
            params,
            imu,
            players,
            queue: RefCell::new(Vec::new()),
            toasts: RefCell::new(Vec::new()),
        }
    }
}

#[pymethods]
impl PyFrame {
    /// Player 0's joystick for this frame.
    #[getter]
    fn input(&self, py: Python<'_>) -> Py<PyJoystick> {
        self.players[0].clone_ref(py)
    }

    /// Player `n`'s joystick (seats 0…7). Out-of-range defaults to player 0.
    fn joystick(&self, py: Python<'_>, n: usize) -> Py<PyJoystick> {
        let i = n.min(self.players.len() - 1);
        self.players[i].clone_ref(py)
    }

    /// A correctly-oriented `(64, 64, 3)` numpy view of one face's region of the
    /// shadow buffer (§4.2).
    ///
    /// The strip stores each face upright with no per-face rotation
    /// (`topo::to_strip` is a pure translation), so the view is a plain stride
    /// slice `pixels[:, x0:x1, :]` — writes land directly in the shadow buffer.
    fn face<'py>(&self, py: Python<'py>, face: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let face = resolve_face(face)?;
        let origin = topo::to_strip(FacePos::new(face, 0, 0).expect("(0,0) valid"));
        let x0 = origin.x as isize;
        let x1 = x0 + i32::from(topo::FACE_SIZE) as isize;
        let full = PySlice::new(py, 0, isize::MAX, 1);
        let xr = PySlice::new(py, x0, x1, 1);
        let key = (full.clone(), xr, full);
        let view = self.pixels.bind(py).as_any().get_item(key)?;
        Ok(view.downcast_into::<PyArray3<u8>>()?)
    }

    /// Write one shadow pixel under a face position (§4.2). Out-of-range `(x, y)`
    /// is ignored, matching cubekit's `Strip::put`.
    fn put(
        &self,
        py: Python<'_>,
        face: &Bound<'_, PyAny>,
        x: i64,
        y: i64,
        color: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let face = resolve_face(face)?;
        let (rgb, _) = parse_color(color)?;
        if !(0..64).contains(&x) || !(0..64).contains(&y) {
            return Ok(());
        }
        let fp = FacePos::new(face, x as u8, y as u8).expect("checked 0..=63");
        let p = topo::to_strip(fp);
        let arr = self.pixels.bind(py);
        let mut w = arr.readwrite();
        let mut a = w.as_array_mut();
        let (row, col) = (p.y as usize, p.x as usize);
        a[[row, col, 0]] = rgb[0];
        a[[row, col, 1]] = rgb[1];
        a[[row, col, 2]] = rgb[2];
        Ok(())
    }

    /// Fill the whole shadow buffer with `color` (§4.2).
    #[pyo3(signature = (color=None))]
    fn clear(&self, py: Python<'_>, color: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let rgb = match color {
            Some(c) => parse_color(c)?.0,
            None => [0, 0, 0],
        };
        let arr = self.pixels.bind(py);
        let mut w = arr.readwrite();
        for px in w.as_slice_mut()?.chunks_exact_mut(3) {
            px[0] = rgb[0];
            px[1] = rgb[1];
            px[2] = rgb[2];
        }
        Ok(())
    }

    /// Queue mono text onto a face (§4.2). `align="left"` draws with the cell's
    /// top-left at `xy`; `align="center"` centres over the 64px face at `xy[1]`.
    #[pyo3(signature = (face, s, xy, color, font="5x7", align="left"))]
    fn text(
        &self,
        face: &Bound<'_, PyAny>,
        s: &str,
        xy: (i32, i32),
        color: &Bound<'_, PyAny>,
        font: &str,
        align: &str,
    ) -> PyResult<()> {
        let face = resolve_face(face)?;
        let (_, rgb565) = parse_color(color)?;
        let font = resolve_font(font)?;
        let center = match align {
            "left" => false,
            "center" => true,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "align must be \"left\" or \"center\", not {other:?}"
                )))
            }
        };
        self.queue.borrow_mut().push(DrawCmd::Text {
            face,
            s: s.to_owned(),
            x: xy.0,
            y: xy.1,
            color: rgb565,
            font,
            center,
        });
        Ok(())
    }

    /// Queue an energy-preserving splat per world point — one FFI call for the
    /// whole batch (§4.2).
    #[pyo3(signature = (points, color, radius=1.0))]
    fn splat3(&self, points: &Bound<'_, PyAny>, color: &Bound<'_, PyAny>, radius: f32) -> PyResult<()> {
        let (points, _) = parse_points(points)?;
        let (_, rgb565) = parse_color(color)?;
        self.queue.borrow_mut().push(DrawCmd::Splat3 { points, color: rgb565, radius });
        Ok(())
    }

    /// Queue an overwrite of the nearest surface pixel per world point (§4.2).
    fn set3(&self, points: &Bound<'_, PyAny>, color: &Bound<'_, PyAny>) -> PyResult<()> {
        let (points, _) = parse_points(points)?;
        let (_, rgb565) = parse_color(color)?;
        self.queue.borrow_mut().push(DrawCmd::Set3 { points, color: rgb565 });
        Ok(())
    }

    /// Queue a rasterized surface line between two world points (§4.2).
    fn line3(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, color: &Bound<'_, PyAny>) -> PyResult<()> {
        let a = parse_point(a)?;
        let b = parse_point(b)?;
        let (_, rgb565) = parse_color(color)?;
        self.queue.borrow_mut().push(DrawCmd::Line3 { a, b, color: rgb565 });
        Ok(())
    }

    /// Enqueue a toast (§4.2). Composited after the frame, through cubekit's queue.
    #[pyo3(signature = (text, priority="normal"))]
    fn toast(&self, text: &str, priority: &str) -> PyResult<()> {
        let toast = Toast::banner(text).priority(resolve_priority(priority)?);
        self.toasts.borrow_mut().push(toast);
        Ok(())
    }
}
