//! The PyO3 binding: `PyApp` implements [`cubekit::App`] with
//! `Params = DynParams`, and the process-global handoff that hands the registered
//! Python callables to `PyApp::init` (ledcube-py-spec §3, M1 scope).
//!
//! One app per process. `_run` stores the registration in a global, then hands
//! the cubekit main loop the GIL-released thread; the loop calls back into
//! Python at `init` / `frame` (re-acquiring the GIL each time). All per-pixel and
//! present work stays in Rust — Python only supplies numpy composition.

use std::cell::RefCell;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use numpy::{PyArray3, PyArrayMethods};

use cubekit::app::Category;
use cubekit::backend::fallback::FallbackBackend;
use cubekit::params::{DynParams, ParamSpec};
use cubekit::{run_with_backend_seeded, App, AppInfo, Ctx, Frame};

use crate::buffer::{self, STRIP_H, STRIP_W};
use crate::pyparams::{PyCtx, PyFrameParams};

/// A registered hook: the callable and the number of positional args it accepts
/// (inspected once, on the Python side, at registration — ledcube-py-spec §4.1).
type Hook = (Py<PyAny>, u8);

/// The registration handed from `_run` to `PyApp::init` via [`PENDING`].
struct Pending {
    name: String,
    display_name: String,
    version: String,
    category: Category,
    fps: f32,
    /// The runtime-declared parameter specs (§4.4). Empty when the app declares
    /// no `params=`. Used to build `ctx.params`'s per-key kinds; the seed store is
    /// built from a clone in `_run`.
    specs: Vec<ParamSpec>,
    init: Option<Hook>,
    frame: Hook,
    on_pause: Option<Hook>,
    on_resume: Option<Hook>,
    on_stop: Option<Hook>,
}

/// The one-app-per-process handoff. `_run` fills it; `PyApp::init` takes it.
static PENDING: Mutex<Option<Pending>> = Mutex::new(None);
/// Guards against a second `app.run()` in the same process.
static RUNNING: AtomicBool = AtomicBool::new(false);

/// The per-frame object passed to the Python `frame` callback (ledcube-py-spec
/// §4.2). `pixels` is the persistent RGB888 shadow buffer — the **same** numpy
/// array object every frame (documented; no per-frame invalidation in M1).
#[pyclass(name = "Frame")]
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
    /// Frozen per-frame parameter snapshot (§4.2, §4.4): `f.params.speed`, typed
    /// per the schema, read-only.
    #[pyo3(get)]
    params: Py<PyFrameParams>,
}

/// The cubekit app backed by Python callables.
struct PyApp {
    pixels: Py<PyArray3<u8>>,
    state: Py<PyAny>,
    /// The `ctx` handed to `init`, reused for the lifecycle hooks (§4.3). Bound to
    /// the live [`cubekit::params::ParamStore`] so `ctx.params` reads/writes hit
    /// the same store `cubectl` does.
    ctx: Py<PyCtx>,
    frame: Hook,
    on_pause: Option<Hook>,
    on_resume: Option<Hook>,
    on_stop: Option<Hook>,
    /// `LEDCUBE_FRAME_TAP` sink: one `"<frame_index> <crc32-hex>"` line per frame.
    tap: Option<RefCell<File>>,
    /// `LEDCUBE_MAX_FRAMES` test hook: clean exit after this many frames.
    max_frames: Option<u64>,
    /// App name — the persistence key for the max-frames clean-shutdown flush.
    name: String,
    /// The live parameter store, held so the max-frames exit path can persist the
    /// current snapshot the same way the loop's teardown does.
    store: std::sync::Arc<cubekit::params::ParamStore<DynParams>>,
}

impl PyApp {
    /// Flush the frame tap, ignoring errors (used on the exit paths).
    fn flush_tap(&self) {
        if let Some(tap) = &self.tap {
            let _ = tap.borrow_mut().flush();
        }
    }

    /// Persist the current parameter snapshot to the app's `config.toml`, exactly
    /// as [`cubekit::app::run_with_backend_seeded`]'s teardown does. The
    /// `LEDCUBE_MAX_FRAMES` test hook exits via `process::exit`, bypassing that
    /// teardown, so it calls this first to make max-frames a faithful clean
    /// shutdown for the persistence contract.
    fn flush_params(&self) {
        let path = cubekit::persistence::xdg_config_path(&self.name);
        let _ = cubekit::persistence::save_params(&path, &self.store.snapshot().params);
    }
}

/// Call `cb` with the first `nargs` of `args` (arity truncation, §4.1).
fn call_truncated(py: Python<'_>, cb: &Py<PyAny>, nargs: u8, args: &[Bound<'_, PyAny>]) {
    let n = (nargs as usize).min(args.len());
    let tuple = match PyTuple::new(py, &args[..n]) {
        Ok(t) => t,
        Err(e) => {
            e.print(py);
            return;
        }
    };
    if let Err(e) = cb.bind(py).call1(tuple) {
        e.print(py);
    }
}

impl App for PyApp {
    type Params = DynParams;

    fn init(ctx_rust: &mut Ctx<Self::Params>) -> anyhow::Result<Self> {
        let pending = PENDING
            .lock()
            .expect("PENDING poisoned")
            .take()
            .ok_or_else(|| anyhow::anyhow!("ledcube: no app registered (internal error)"))?;

        // The live parameter store (seeded from the specs ⊕ persisted config by
        // `run_with_backend_seeded`); `ctx.params` and every frame snapshot read
        // from it.
        let store = std::sync::Arc::clone(ctx_rust.params());

        let tap = std::env::var_os("LEDCUBE_FRAME_TAP").and_then(|path| {
            match OpenOptions::new().create(true).append(true).open(&path) {
                Ok(f) => Some(RefCell::new(f)),
                Err(e) => {
                    eprintln!("ledcube: cannot open LEDCUBE_FRAME_TAP {path:?}: {e}");
                    None
                }
            }
        });
        let max_frames = std::env::var("LEDCUBE_MAX_FRAMES")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());

        Python::with_gil(|py| -> anyhow::Result<Self> {
            // The persistent zero-copy shadow buffer (RGB888, row-major).
            let pixels = PyArray3::<u8>::zeros(py, [STRIP_H, STRIP_W, 3], false).unbind();

            // The ctx handed to init + the lifecycle hooks (§4.3): `ctx.params`
            // over the live store, with per-key kinds from the specs.
            let ctx_obj = PyCtx::build(py, store.clone(), &pending.specs).map_err(|e| {
                e.print(py);
                anyhow::anyhow!("ledcube: cannot build ctx")
            })?;

            // init(ctx) -> state.
            let state: Py<PyAny> = match &pending.init {
                Some((cb, nargs)) => {
                    let n = (*nargs as usize).min(1);
                    let res = if n == 0 {
                        cb.bind(py).call0()
                    } else {
                        cb.bind(py).call1((ctx_obj.bind(py),))
                    };
                    match res {
                        Ok(obj) => obj.unbind(),
                        Err(e) => {
                            e.print(py);
                            anyhow::bail!("ledcube: exception in init");
                        }
                    }
                }
                None => py.None(),
            };

            Ok(PyApp {
                pixels,
                state,
                ctx: ctx_obj,
                frame: pending.frame,
                on_pause: pending.on_pause,
                on_resume: pending.on_resume,
                on_stop: pending.on_stop,
                tap,
                max_frames,
                name: pending.name.clone(),
                store,
            })
        })
    }

    fn frame(&mut self, f: &mut Frame<Self::Params>) {
        let dt = f.dt().as_secs_f64();
        let dt_raw = f.dt_raw().as_secs_f64();
        let elapsed = f.elapsed().as_secs_f64();
        let frame_index = f.frame_index();

        // Snapshot this frame's params out of the loop's already-applied store
        // snapshot (the loop drains `cubectl`/preset writes before calling us, so
        // a change delivered this iteration is visible here). Built without the
        // GIL; wrapped into a Python object below.
        let params_snapshot = PyFrameParams::from_dyn(f.params());

        // 1. Run the Python frame callback, then convert the shadow buffer into
        //    the strip (both need the GIL). A slow Python frame only slows this
        //    app — every other thread is pure Rust and never takes the GIL.
        Python::with_gil(|py| {
            let params_obj = match Bound::new(py, params_snapshot) {
                Ok(o) => o.unbind(),
                Err(e) => {
                    e.print(py);
                    self.flush_tap();
                    std::process::exit(1);
                }
            };
            let frame_obj = match Bound::new(
                py,
                PyFrame {
                    pixels: self.pixels.clone_ref(py),
                    dt,
                    dt_raw,
                    elapsed,
                    frame_index,
                    params: params_obj,
                },
            ) {
                Ok(o) => o,
                Err(e) => {
                    e.print(py);
                    self.flush_tap();
                    std::process::exit(1);
                }
            };

            let (cb, nargs) = &self.frame;
            let res = if *nargs >= 2 {
                cb.bind(py)
                    .call1((frame_obj.as_any(), self.state.bind(py)))
            } else {
                cb.bind(py).call1((frame_obj.as_any(),))
            };
            if let Err(e) = res {
                // Uncaught frame exception: traceback to stderr, nonzero exit so
                // systemd's Restart= applies (ledcube-py-spec §3).
                e.print(py);
                self.flush_tap();
                std::process::exit(1);
            }

            // Shadow RGB888 -> strip Rgb565 (fast path, no per-pixel Python).
            let ro = self.pixels.bind(py).readonly();
            match ro.as_slice() {
                Ok(src) => buffer::shadow_to_strip(src, f.pixels_mut()),
                Err(e) => eprintln!("ledcube: shadow buffer not contiguous: {e}"),
            }
        });

        // 2. Present-side debug/test hooks (no GIL needed).
        if self.tap.is_some() || self.max_frames.is_some() {
            let crc = buffer::strip_crc32(f.pixels_mut());
            if let Some(tap) = &self.tap {
                let mut fh = tap.borrow_mut();
                let _ = writeln!(fh, "{frame_index} {crc:08x}");
                let _ = fh.flush();
            }
            if let Some(max) = self.max_frames {
                if frame_index + 1 >= max {
                    // Tap already flushed above. `process::exit` runs no
                    // destructors, so do what the loop teardown + `AdminServer`
                    // drop would: persist params and remove the socket file.
                    self.flush_params();
                    let _ = std::fs::remove_file(cubekit::adminsock::socket_path(&self.name));
                    std::process::exit(0);
                }
            }
        }
    }

    fn on_pause(&mut self, _ctx: &mut Ctx<Self::Params>, _causes: cubekit::runtime::PauseCauses) {
        if let Some((cb, nargs)) = &self.on_pause {
            Python::with_gil(|py| {
                let args = [
                    self.ctx.bind(py).clone().into_any(),
                    self.state.bind(py).clone(),
                    py.None().into_bound(py),
                ];
                call_truncated(py, cb, *nargs, &args);
            });
        }
    }

    fn on_resume(&mut self, _ctx: &mut Ctx<Self::Params>) {
        if let Some((cb, nargs)) = &self.on_resume {
            Python::with_gil(|py| {
                let args = [
                    self.ctx.bind(py).clone().into_any(),
                    self.state.bind(py).clone(),
                ];
                call_truncated(py, cb, *nargs, &args);
            });
        }
    }

    fn on_stop(&mut self, _ctx: &mut Ctx<Self::Params>) {
        if let Some((cb, nargs)) = &self.on_stop {
            Python::with_gil(|py| {
                let args = [
                    self.ctx.bind(py).clone().into_any(),
                    self.state.bind(py).clone(),
                ];
                call_truncated(py, cb, *nargs, &args);
            });
        }
        self.flush_tap();
    }
}

/// Read a hook attribute pair (`<attr>` callable-or-None, `<attr>_nargs` int).
fn read_hook(app: &Bound<'_, PyAny>, attr: &str) -> PyResult<Option<Hook>> {
    let cb = app.getattr(attr)?;
    if cb.is_none() {
        return Ok(None);
    }
    let nargs: u8 = app.getattr(format!("{attr}_nargs"))?.extract()?;
    Ok(Some((cb.unbind(), nargs)))
}

/// Entry point called by `App.run()` on the Python side. Registers the app's
/// callables and drives the cubekit fallback-backend main loop to completion.
///
/// One app per process: a second call raises `RuntimeError`.
#[pyfunction]
#[pyo3(name = "_run")]
fn run(py: Python<'_>, app: &Bound<'_, PyAny>) -> PyResult<()> {
    use pyo3::exceptions::{PyRuntimeError, PyValueError};

    if RUNNING.swap(true, Ordering::SeqCst) {
        return Err(PyRuntimeError::new_err(
            "ledcube: app.run() was already called — one app per process",
        ));
    }

    let name: String = app.getattr("name")?.extract()?;
    let display_name: String = app.getattr("display_name")?.extract()?;
    let version: String = app.getattr("version")?.extract()?;
    let category_s: String = app.getattr("category")?.extract()?;
    let fps: f32 = app.getattr("fps")?.extract()?;

    let category = match category_s.as_str() {
        "game" => Category::Game,
        "info" => Category::Info,
        _ => Category::Animation,
    };

    let frame = read_hook(app, "_frame")?
        .ok_or_else(|| PyValueError::new_err("ledcube: an @app.frame hook is required"))?;

    // The runtime-declared parameter schema (§4.4). Introspected on the Python
    // side into `_param_specs` + `_schema_version`; here they become the
    // `DynParams` seed that `run_with_backend_seeded` overlays persisted config
    // onto. An app with no `params=` seeds the empty `DynParams::default()`.
    let (specs, schema_version) = crate::pyparams::build_specs(app)?;
    let seed = if specs.is_empty() {
        DynParams::default()
    } else {
        DynParams::new(specs.clone(), schema_version)
    };

    let pending = Pending {
        name,
        display_name,
        version,
        category,
        fps,
        specs,
        init: read_hook(app, "_init")?,
        frame,
        on_pause: read_hook(app, "_on_pause")?,
        on_resume: read_hook(app, "_on_resume")?,
        on_stop: read_hook(app, "_on_stop")?,
    };

    // Build the AppInfo. Its &'static str fields are satisfied by a
    // once-per-process leak — accepted for a process that runs exactly one app
    // (ledcube-py-spec §3).
    let info = AppInfo {
        name: Box::leak(pending.name.clone().into_boxed_str()),
        display_name: Box::leak(pending.display_name.clone().into_boxed_str()),
        version: Box::leak(pending.version.clone().into_boxed_str()),
        category: pending.category,
        fps: pending.fps,
        ..AppInfo::defaults()
    };

    *PENDING.lock().expect("PENDING poisoned") = Some(pending);

    // Release the GIL for the whole loop; PyApp re-acquires it per callback.
    let result = py.allow_threads(|| {
        let backend = FallbackBackend::new(info.display_name)
            .map_err(|e| format!("ledcube: cannot open the fallback window: {e}"))?;
        run_with_backend_seeded::<PyApp, _>(info, backend, seed)
            .map_err(|e| format!("ledcube: {e}"))
    });

    result.map_err(PyRuntimeError::new_err)
}

/// Register the extension surface into the `_native` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFrame>()?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    Ok(())
}
