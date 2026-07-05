//! The params binding (ledcube-py-spec §4.4, M2): introspected specs → cubekit
//! [`DynParams`], the frozen per-frame snapshot (`f.params`), and the setup-time
//! store handle (`ctx.params`).
//!
//! Everything here is a thin adapter over cubekit's `DynParams` / `ParamStore` —
//! validation, clamping, enum/type/read-only rejection, persistence and the
//! `cubectl`/preset round-trip are all cubekit's, unchanged. This module only
//! converts the Python spec tuples into `ParamSpec`s and marshals `ParamValue`s
//! across the FFI boundary.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyAttributeError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyString};
use pyo3::IntoPyObject;

use cubekit::__private::cube_proto::ParamValue;
use cubekit::params::{DynParams, ParamKind, ParamSpec, ParamStore, Params as _};

/// Build the `ParamSpec` list + schema version from the app's `_param_specs`
/// (the wire tuples the Python `Params` introspection produced, §4.4).
pub fn build_specs(app: &Bound<'_, PyAny>) -> PyResult<(Vec<ParamSpec>, u32)> {
    let schema_version: u32 = app.getattr("_schema_version")?.extract()?;
    let raw = app.getattr("_param_specs")?;
    let mut specs = Vec::new();
    for item in raw.try_iter()? {
        specs.push(spec_from_tuple(&item?)?);
    }
    Ok((specs, schema_version))
}

/// One `(key, kind, default, min, max, step, choices, group, shareable,
/// read_only)` tuple → a [`ParamSpec`]. The Python side has already validated the
/// declaration, so a malformed tuple here is an internal error.
fn spec_from_tuple(t: &Bound<'_, PyAny>) -> PyResult<ParamSpec> {
    let key: String = t.get_item(0)?.extract()?;
    let kind_s: String = t.get_item(1)?.extract()?;
    let default_any = t.get_item(2)?;
    let min_any = t.get_item(3)?;
    let max_any = t.get_item(4)?;
    let step_any = t.get_item(5)?;
    let choices_any = t.get_item(6)?;
    let group: Option<String> = t.get_item(7)?.extract()?;
    let shareable: bool = t.get_item(8)?.extract()?;
    let read_only: bool = t.get_item(9)?.extract()?;

    let (kind, default, step) = match kind_s.as_str() {
        "int" => (
            ParamKind::Int {
                min: opt_extract(&min_any)?,
                max: opt_extract(&max_any)?,
            },
            ParamValue::Int(default_any.extract()?),
            opt_extract::<i64>(&step_any)?.map(ParamValue::Int),
        ),
        "float" => (
            ParamKind::Float {
                min: opt_extract(&min_any)?,
                max: opt_extract(&max_any)?,
            },
            ParamValue::Float(default_any.extract()?),
            opt_extract::<f64>(&step_any)?.map(ParamValue::Float),
        ),
        "bool" => (
            ParamKind::Bool,
            ParamValue::Bool(default_any.extract()?),
            None,
        ),
        "enum" => (
            ParamKind::Enum {
                variants: choices_any.extract()?,
            },
            ParamValue::Enum(default_any.extract()?),
            None,
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "ledcube: unknown param kind {other:?} (internal error)"
            )));
        }
    };

    Ok(ParamSpec {
        key,
        kind,
        default,
        step,
        group,
        shareable,
        read_only,
    })
}

/// Extract `Some(T)` from a Python value, or `None` when it is `None`.
fn opt_extract<'py, T: FromPyObject<'py>>(v: &Bound<'py, PyAny>) -> PyResult<Option<T>> {
    if v.is_none() {
        Ok(None)
    } else {
        Ok(Some(v.extract()?))
    }
}

/// Convert a [`ParamValue`] into a typed Python object (enum → `str`, int → `int`,
/// float → `float`, bool → `bool`). Value kinds outside the v1 Python surface
/// (color/vec) stringify defensively — the Python schema can never declare them.
pub fn param_value_to_py<'py>(py: Python<'py>, v: &ParamValue) -> Bound<'py, PyAny> {
    match v {
        ParamValue::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        ParamValue::Int(i) => (*i).into_pyobject(py).unwrap().into_any(),
        ParamValue::Float(f) => (*f).into_pyobject(py).unwrap().into_any(),
        ParamValue::String(s) | ParamValue::Enum(s) => PyString::new(py, s).into_any(),
        other => PyString::new(py, &format!("{other:?}")).into_any(),
    }
}

/// Convert a Python value into a [`ParamValue`] of the parameter's declared
/// `kind`, so a Python `int` set on a `float` param becomes `Float(..)` (matching
/// what `cubectl` sends). A Python `bool` is rejected for numeric params — it is
/// otherwise a valid `int` and would silently coerce.
pub fn py_to_param_value(kind: &ParamKind, value: &Bound<'_, PyAny>) -> PyResult<ParamValue> {
    match kind {
        ParamKind::Int { .. } => {
            if value.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err("expected an int, got a bool"));
            }
            Ok(ParamValue::Int(value.extract()?))
        }
        ParamKind::Float { .. } => {
            if value.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err("expected a float, got a bool"));
            }
            Ok(ParamValue::Float(value.extract()?))
        }
        ParamKind::Bool => Ok(ParamValue::Bool(value.extract()?)),
        ParamKind::Enum { .. } => Ok(ParamValue::Enum(value.extract()?)),
    }
}

/// The frozen per-frame parameter snapshot exposed as `f.params` (§4.2, §4.4).
///
/// Attribute access is typed per the schema (`f.params.speed`); attribute writes
/// raise — it is a read-only snapshot, live writes arrive via `cubectl` / the
/// admin socket (app-side writes are not in M2).
#[pyclass(name = "FrameParams")]
pub struct PyFrameParams {
    values: Vec<(String, ParamValue)>,
}

impl PyFrameParams {
    /// Snapshot the current values out of the frame's `DynParams`.
    pub fn from_dyn(params: &DynParams) -> Self {
        Self {
            values: params
                .all()
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
        }
    }
}

#[pymethods]
impl PyFrameParams {
    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        for (k, v) in &self.values {
            if k == name {
                return Ok(param_value_to_py(py, v));
            }
        }
        Err(PyAttributeError::new_err(format!(
            "frame params snapshot has no parameter {name:?}"
        )))
    }

    fn __setattr__(&self, name: &str, _value: Bound<'_, PyAny>) -> PyResult<()> {
        Err(PyAttributeError::new_err(format!(
            "f.params is a read-only per-frame snapshot; write {name:?} via \
             `cubectl set` or the admin socket (app-side writes are not in M2)"
        )))
    }

    fn __repr__(&self) -> String {
        let inner: Vec<String> = self
            .values
            .iter()
            .map(|(k, v)| format!("{k}={v:?}"))
            .collect();
        format!("FrameParams({})", inner.join(", "))
    }
}

/// The setup-time parameter store handle exposed as `ctx.params` (§4.3).
///
/// Backed by the app's live [`ParamStore`], so a write here is the same write
/// `cubectl` would make (validated + clamped by `DynParams`) and is visible from
/// the very first frame.
#[pyclass(name = "ParamStore")]
pub struct PyParamStore {
    store: Arc<ParamStore<DynParams>>,
    kinds: HashMap<String, ParamKind>,
}

#[pymethods]
impl PyParamStore {
    /// Read one parameter, typed per the schema.
    fn get<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        match self.store.snapshot().params.get(key) {
            Some(v) => Ok(param_value_to_py(py, &v)),
            None => Err(PyKeyError::new_err(format!("unknown parameter: {key}"))),
        }
    }

    /// Validate, clamp and apply one write against the live store (same path as
    /// `cubectl set`). Raises on an unknown key, a type mismatch, or a bad enum.
    fn set(&self, key: &str, value: Bound<'_, PyAny>) -> PyResult<()> {
        let Some(kind) = self.kinds.get(key) else {
            return Err(PyKeyError::new_err(format!("unknown parameter: {key}")));
        };
        let pv = py_to_param_value(kind, &value)?;
        self.store
            .set(key, pv)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }
}

/// The `ctx` object passed to `init` and the lifecycle hooks (§4.3). v1 surface:
/// `ctx.params` (the store handle above), `ctx.set_fps`, and the blob-persistence
/// pair `ctx.load_blob` / `ctx.save_blob` (§4.3, §7.2#15). The async `Ctx` surface
/// is unbound in v1 (§4.3, §9).
#[pyclass(name = "Ctx")]
pub struct PyCtx {
    #[pyo3(get)]
    params: Py<PyParamStore>,
    /// The app name — the persistence key for `load_blob`/`save_blob`.
    name: String,
    /// A pending fps set via `ctx.set_fps`, applied to the live cubekit `Ctx` by
    /// [`crate::pyapp`] right after `init` and the lifecycle hooks return (the
    /// Rust `Ctx` is owned by the loop, not reachable from a Python callback).
    fps: Arc<Mutex<Option<f32>>>,
}

impl PyCtx {
    /// Build a `ctx` bound to `store`, with `specs` supplying the per-key kinds
    /// that `ctx.params.set` coerces against, `name` the persistence key, and
    /// `fps` the shared cell [`crate::pyapp`] drains to honour `ctx.set_fps`.
    pub fn build(
        py: Python<'_>,
        store: Arc<ParamStore<DynParams>>,
        specs: &[ParamSpec],
        name: String,
        fps: Arc<Mutex<Option<f32>>>,
    ) -> PyResult<Py<PyCtx>> {
        let kinds = specs
            .iter()
            .map(|s| (s.key.clone(), s.kind.clone()))
            .collect();
        let store_obj = Py::new(py, PyParamStore { store, kinds })?;
        Py::new(py, PyCtx { params: store_obj, name, fps })
    }
}

#[pymethods]
impl PyCtx {
    /// Set the target frame rate (§4.3). Takes effect from the next frame.
    fn set_fps(&self, fps: f32) {
        *self.fps.lock().expect("fps cell poisoned") = Some(fps);
    }

    /// Load a named blob persisted for this app, or `None` if absent (§7.2#15).
    fn load_blob<'py>(&self, py: Python<'py>, name: &str) -> Option<Bound<'py, PyBytes>> {
        cubekit::persistence::load_blob(&self.name, name).map(|b| PyBytes::new(py, &b))
    }

    /// Atomically persist `data` as the named blob for this app (§7.2#15).
    fn save_blob(&self, name: &str, data: &[u8]) -> PyResult<()> {
        cubekit::persistence::save_atomic(&self.name, name, data)
            .map_err(|e| PyValueError::new_err(format!("save_blob({name:?}) failed: {e}")))
    }
}

/// Register the params surface into the `_native` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFrameParams>()?;
    m.add_class::<PyParamStore>()?;
    m.add_class::<PyCtx>()?;
    Ok(())
}
