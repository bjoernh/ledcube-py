//! `ledcube._native` — the PyO3 extension binding the cubekit runtime to Python
//! (ledcube-py-spec §3). M1 walking skeleton: `App` + `@app.frame` + `f.pixels`
//! numpy composition on the fallback backend.

mod buffer;
mod pyapp;
mod pyparams;

use pyo3::prelude::*;

/// The extension module (`import ledcube._native`).
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pyparams::register(m)?;
    pyapp::register(m)
}
