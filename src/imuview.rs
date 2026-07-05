//! The per-frame IMU surface (ledcube-py-spec §4.2): `f.imu`.
//!
//! Like the joystick, the live [`ImuView`] borrows the cubekit `Frame`, so its
//! values are snapshotted into owned data before the Python callback. Total even
//! with no device: the fallback reports `available == False` with a unit downward
//! gravity (see cubekit's `ImuState::fallback`).

use numpy::PyArray1;
use pyo3::prelude::*;

use cubekit::imu::ImuView;

use crate::convert::face_name;

/// An owned snapshot of a frame's IMU view.
#[derive(Clone, Copy)]
pub struct ImuSnap {
    available: bool,
    gravity: [f32; 3],
    up_face: &'static str,
    shake: f32,
}

impl ImuSnap {
    /// Capture the current IMU estimate.
    #[must_use]
    pub fn capture(view: &ImuView<'_>) -> Self {
        let g = view.gravity();
        Self {
            available: view.available(),
            gravity: [g.x, g.y, g.z],
            up_face: face_name(view.up_face()),
            shake: view.shake().map_or(0.0, |s| s.magnitude),
        }
    }
}

/// The IMU accessor for one frame (ledcube-py-spec §4.2).
#[pyclass(name = "Imu")]
pub struct PyImu {
    snap: ImuSnap,
}

impl PyImu {
    /// Wrap a snapshot.
    #[must_use]
    pub fn new(snap: ImuSnap) -> Self {
        Self { snap }
    }
}

#[pymethods]
impl PyImu {
    /// Whether a live IMU device is present (`False` for the fallback).
    #[getter]
    fn available(&self) -> bool {
        self.snap.available
    }

    /// The unit downward gravity vector in the cube frame, as a `(3,)` float32
    /// ndarray.
    #[getter]
    fn gravity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, &self.snap.gravity)
    }

    /// The dominant "up" face name (`"front"…"bottom"`).
    #[getter]
    fn up_face(&self) -> &'static str {
        self.snap.up_face
    }

    /// The shake magnitude this frame (`0.0` when no shake / no device).
    #[getter]
    fn shake(&self) -> f32 {
        self.snap.shake
    }
}
