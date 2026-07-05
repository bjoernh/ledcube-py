//! Metadata emission (ledcube-py-spec §8.2): `manifest.toml` + `schema.toml` for a
//! Python app, produced by **cubekit's own `emit` module** through the binding — so
//! a Python app's manifest is correct by the same construction as a Rust app's
//! (cubekit-spec §9.4, "agree by construction"). `python -m ledcube emit` calls the
//! `_emit_manifest` / `_emit_schema` functions here.
//!
//! [`build_appinfo`] turns the Python `App`'s attributes (name, catalog metadata,
//! `Requires`) into a cubekit [`AppInfo`]. Its `&'static str` fields are satisfied
//! by a once-per-process leak — accepted for a one-shot emit process (and reused by
//! `_run`, which also runs exactly one app per process).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use cubekit::app::{AppInfo, Category, Input, Requires, Sensor};
use cubekit::params::{DynParams, Params as _};
use cubekit::__private::cube_config;

use crate::pyparams::build_specs;

/// Leak an owned `String` into a `&'static str`. One app per process, so the
/// handful of leaks over an emit/run lifetime is a non-issue (ledcube-py-spec §3).
fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// Parse a lowercase accent token into [`cube_config::Accent`] (SDS v7.1 §A2). The
/// closed core palette; an unknown token is an author error surfaced clearly.
fn parse_accent(s: &str) -> PyResult<cube_config::Accent> {
    use cube_config::Accent::*;
    Ok(match s {
        "red" => Red,
        "amber" => Amber,
        "yellow" => Yellow,
        "green" => Green,
        "cyan" => Cyan,
        "blue" => Blue,
        "violet" => Violet,
        "magenta" => Magenta,
        other => {
            return Err(PyValueError::new_err(format!(
                "accent {other:?} is not one of the core palette tokens \
                 (red, amber, yellow, green, cyan, blue, violet, magenta)"
            )))
        }
    })
}

/// Map a Python category string to a cubekit [`Category`].
fn category_of(s: &str) -> Category {
    match s {
        "game" => Category::Game,
        "info" => Category::Info,
        _ => Category::Animation,
    }
}

/// Build a cubekit [`AppInfo`] from the Python `App`'s attributes — the single
/// source of truth for both the emitted manifest and the runtime info in `_run`.
///
/// Requires/catalog fields are read from the flat attributes the Python `App`
/// normalizes them into (`_requires_inputs`, `_players`, `_accent`, …), so this
/// stays a straight marshal with no Python-object introspection beyond `getattr`.
pub fn build_appinfo(app: &Bound<'_, PyAny>) -> PyResult<AppInfo> {
    let name: String = app.getattr("name")?.extract()?;
    let display_name: String = app.getattr("display_name")?.extract()?;
    let version: String = app.getattr("version")?.extract()?;
    let category_s: String = app.getattr("category")?.extract()?;
    let fps: f32 = app.getattr("fps")?.extract()?;

    // [requires]
    let inputs_s: Vec<String> = app.getattr("_requires_inputs")?.extract()?;
    let sensors_s: Vec<String> = app.getattr("_requires_sensors")?.extract()?;
    let network: bool = app.getattr("_requires_network")?.extract()?;

    let mut inputs: Vec<Input> = Vec::with_capacity(inputs_s.len());
    for i in &inputs_s {
        match i.as_str() {
            "joystick" => inputs.push(Input::Joystick),
            other => {
                return Err(PyValueError::new_err(format!(
                    "requires: unknown input {other:?} (supported: joystick)"
                )))
            }
        }
    }
    let mut sensors: Vec<Sensor> = Vec::with_capacity(sensors_s.len());
    for s in &sensors_s {
        match s.as_str() {
            "imu" => sensors.push(Sensor::Imu),
            other => {
                return Err(PyValueError::new_err(format!(
                    "requires: unknown sensor {other:?} (supported: imu)"
                )))
            }
        }
    }

    // Catalog metadata (SDS v7.1 §A1); each is optional.
    let accent: Option<String> = app.getattr("_accent")?.extract()?;
    let accent = accent.as_deref().map(parse_accent).transpose()?;
    let description: Option<String> = app.getattr("_description")?.extract()?;
    let preview: Option<String> = app.getattr("_preview")?.extract()?;
    let players: Option<(u32, u32)> = app.getattr("_players")?.extract()?;
    let idle_blank: bool = app.getattr("_idle_blank")?.extract()?;

    Ok(AppInfo {
        name: leak(name),
        display_name: leak(display_name),
        version: leak(version),
        category: category_of(&category_s),
        idle_blank,
        requires: Requires {
            inputs: inputs.leak(),
            sensors: sensors.leak(),
            network,
        },
        fps,
        overlay_provides: false,
        accent,
        description: description.map(leak),
        preview: preview.map(leak),
        players,
    })
}

/// `manifest.toml` for the app, via cubekit's `emit_manifest` (ledcube-py-spec §8.2).
#[pyfunction]
#[pyo3(name = "_emit_manifest")]
pub fn emit_manifest(app: &Bound<'_, PyAny>) -> PyResult<String> {
    let info = build_appinfo(app)?;
    Ok(cubekit::emit::emit_manifest(&info))
}

/// `schema.toml` for the app's declared params (ledcube-py-spec §8.2).
///
/// cubekit's `emit_schema::<P>` renders `P::default().schema()`, which for a
/// runtime `DynParams` carries no specs — so build the real `DynParams` from the
/// app's `_param_specs` and render *its* schema through the same
/// `cube_config::schema_to_toml` serializer the loader consumes.
#[pyfunction]
#[pyo3(name = "_emit_schema")]
pub fn emit_schema(app: &Bound<'_, PyAny>) -> PyResult<String> {
    let name: String = app.getattr("name")?.extract()?;
    let (specs, schema_version) = build_specs(app)?;
    let params = DynParams::new(specs, schema_version);
    Ok(cube_config::schema_to_toml(&params.schema(&name)))
}

/// Register the emit functions into the `_native` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(emit_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(emit_schema, m)?)?;
    Ok(())
}
