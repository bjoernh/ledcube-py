//! Module re-exports of the cubekit helper hoists (ledcube-py-spec §4.4, §7.2):
//! `ledcube.Rng`, `ledcube.StepAccumulator`, and the vectorized `ledcube.noise` /
//! `ledcube.topo` functions. Thin wrappers over cubekit so a Python app and a
//! Rust app get bit-identical noise/RNG/topology.

use std::time::Duration;

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use cubekit::noise;
use cubekit::rng::Rng;
use cubekit::time::StepAccumulator;
use cubekit::topo::{self, FacePos};

use crate::convert::{dir_from_name, dir_name, face_from_name, face_name, parse_points};

/// SplitMix64 seeded RNG (§4.4) — `ledcube.Rng`. Deterministic from its seed:
/// `Rng(0).next_u64() == 0xE220A8397B1DCDAF`.
#[pyclass(name = "Rng")]
pub struct PyRng {
    inner: Rng,
}

#[pymethods]
impl PyRng {
    /// Seed the RNG (the seed is the initial state verbatim).
    #[new]
    fn new(seed: u64) -> Self {
        Self { inner: Rng::new(seed) }
    }

    /// The next pseudo-random `u64`.
    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// The next pseudo-random `u32` (the high half of a step).
    fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    /// A pseudo-random `u32` uniform-ish in `0..n` (`range(0)` and `range(1)` are
    /// `0`).
    fn range(&mut self, n: u32) -> u32 {
        self.inner.range(n)
    }

    /// A coin flip that is `True` with probability `p` (clamped to `0..=1`).
    fn chance(&mut self, p: f32) -> bool {
        self.inner.chance(p)
    }

    /// A pseudo-random `f32` in `[-1.0, 1.0)`.
    fn jitter(&mut self) -> f32 {
        self.inner.jitter()
    }
}

/// Fixed-timestep accumulator with catch-up clamp (§4.4) — `ledcube.StepAccumulator`.
#[pyclass(name = "StepAccumulator")]
pub struct PyStepAccumulator {
    inner: StepAccumulator,
}

#[pymethods]
impl PyStepAccumulator {
    /// A new accumulator running at `hz` steps per second.
    #[new]
    fn new(hz: f32) -> PyResult<Self> {
        if !hz.is_finite() || hz <= 0.0 {
            return Err(PyValueError::new_err("step rate must be positive"));
        }
        Ok(Self { inner: StepAccumulator::new(hz) })
    }

    /// Add `dt` seconds of real time and return how many fixed steps are due this
    /// frame (capped at cubekit's `MAX_CATCHUP_STEPS`). Loop the returned count to
    /// advance your simulation.
    fn drain(&mut self, dt: f64) -> u32 {
        self.inner.drain(Duration::from_secs_f64(dt.max(0.0)), || {})
    }

    /// The current step rate, in steps per second.
    #[getter]
    fn hz(&self) -> f32 {
        self.inner.hz()
    }

    /// Change the step rate (the carried sub-step remainder is preserved).
    fn set_hz(&mut self, hz: f32) -> PyResult<()> {
        if !hz.is_finite() || hz <= 0.0 {
            return Err(PyValueError::new_err("step rate must be positive"));
        }
        self.inner.set_hz(hz);
        Ok(())
    }
}

/// `ledcube.noise.value3(points)` — trilinear value noise, vectorized over an
/// `(N, 3)` ndarray (one FFI call). A single `(3,)`/tuple point returns a float.
#[pyfunction]
pub fn noise_value3(py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let (pts, single) = parse_points(points)?;
    let out: Vec<f32> = pts.iter().map(|&p| noise::value_noise_3d(p)).collect();
    scalar_or_array(py, out, single)
}

/// `ledcube.noise.fbm(points, octaves=, lacunarity=, gain=)` — fBm over value
/// noise, vectorized over an `(N, 3)` ndarray (one FFI call).
#[pyfunction]
#[pyo3(signature = (points, octaves=4, lacunarity=2.0, gain=0.5))]
pub fn noise_fbm(
    py: Python<'_>,
    points: &Bound<'_, PyAny>,
    octaves: u32,
    lacunarity: f32,
    gain: f32,
) -> PyResult<PyObject> {
    let (pts, single) = parse_points(points)?;
    let out: Vec<f32> = pts.iter().map(|&p| noise::fbm(p, octaves, lacunarity, gain)).collect();
    scalar_or_array(py, out, single)
}

/// Return a Python float for a single-point input, else a `(N,)` float32 ndarray.
fn scalar_or_array(py: Python<'_>, out: Vec<f32>, single: bool) -> PyResult<PyObject> {
    if single {
        Ok(out[0].into_pyobject(py)?.into_any().unbind())
    } else {
        Ok(PyArray1::from_vec(py, out).into_any().unbind())
    }
}

/// Build a validated [`FacePos`] from a face name + coordinates, or raise.
fn facepos(face: &str, x: i64, y: i64) -> PyResult<FacePos> {
    let f = face_from_name(face)
        .ok_or_else(|| PyValueError::new_err(format!("unknown face {face:?}")))?;
    if !(0..64).contains(&x) || !(0..64).contains(&y) {
        return Err(PyValueError::new_err(format!(
            "face coordinates must be 0..=63, got ({x}, {y})"
        )));
    }
    Ok(FacePos::new(f, x as u8, y as u8).expect("checked 0..=63"))
}

/// `ledcube.topo.to_world` — the world-space point of a face pixel.
#[pyfunction]
pub fn topo_to_world(face: &str, x: i64, y: i64) -> PyResult<(f32, f32, f32)> {
    let w = topo::to_world(facepos(face, x, y)?);
    Ok((w.x, w.y, w.z))
}

/// `ledcube.topo.to_strip` — the `(x, y)` pixel of a face position in the 384×64
/// strip.
#[pyfunction]
pub fn topo_to_strip(face: &str, x: i64, y: i64) -> PyResult<(i32, i32)> {
    let p = topo::to_strip(facepos(face, x, y)?);
    Ok((p.x, p.y))
}

/// `ledcube.topo.step` — one pixel step in `dir`, crossing face edges (position
/// and heading rotate). Returns `(face, x, y, dir)`.
#[pyfunction]
pub fn topo_step(face: &str, x: i64, y: i64, dir: &str) -> PyResult<(String, u8, u8, String)> {
    let d = dir_from_name(dir)
        .ok_or_else(|| PyValueError::new_err(format!("unknown direction {dir:?}")))?;
    let (np, nd) = topo::step(facepos(face, x, y)?, d);
    Ok((face_name(np.face()).to_owned(), np.x(), np.y(), dir_name(nd).to_owned()))
}

/// Register the helper re-exports (Rng, StepAccumulator, noise + topo functions)
/// into the `_native` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRng>()?;
    m.add_class::<PyStepAccumulator>()?;
    m.add_function(wrap_pyfunction!(noise_value3, m)?)?;
    m.add_function(wrap_pyfunction!(noise_fbm, m)?)?;
    m.add_function(wrap_pyfunction!(topo_to_world, m)?)?;
    m.add_function(wrap_pyfunction!(topo_to_strip, m)?)?;
    m.add_function(wrap_pyfunction!(topo_step, m)?)?;
    Ok(())
}
