//! `ledcube._native` — the PyO3 extension binding the cubekit runtime to Python
//! (ledcube-py-spec §3). M3 binds the remaining v1 surface: input, IMU, text,
//! toasts, batched 3D drawing, blob persistence, and the topo/noise/rng helper
//! re-exports, plus the `remote` backend for rendering on a real cube over LAN.

mod buffer;
mod convert;
mod emit;
mod frame;
mod helpers;
mod imuview;
mod joystick;
mod pyapp;
mod pyparams;

use pyo3::prelude::*;

/// The extension module (`import ledcube._native`).
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pyparams::register(m)?;
    pyapp::register(m)?;
    emit::register(m)?;
    helpers::register(m)
}
