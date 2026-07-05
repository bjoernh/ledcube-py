//! The PyO3 binding: `PyApp` implements [`cubekit::App`] with
//! `Params = DynParams`, and the process-global handoff that hands the registered
//! Python callables to `PyApp::init` (ledcube-py-spec §3).
//!
//! One app per process. `_run` selects the backend from the environment (fallback
//! dev window, or the M3 `remote` transport when `CUBE_HOST`/`CUBE_FRAME_HOST` are
//! set), stores the registration in a global, then hands the cubekit main loop the
//! GIL-released thread; the loop calls back into Python at `init` / `frame` /
//! lifecycle hooks. All per-pixel and present work stays in Rust — Python supplies
//! numpy composition and queued draw ops.

use std::cell::RefCell;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use embedded_graphics::geometry::Point;
use numpy::{PyArray3, PyArrayMethods};

use cubekit::params::{DynParams, ParamSpec};
use cubekit::render::text;
use cubekit::{run_with_backend_seeded, App, AppInfo, Ctx, Frame};

use crate::buffer::{self, STRIP_H, STRIP_W};
use crate::frame::{DrawCmd, PyFrame};
use crate::imuview::{ImuSnap, PyImu};
use crate::joystick::{JoystickSnap, PyJoystick};
use crate::pyparams::{PyCtx, PyFrameParams};

/// A registered hook: the callable and the number of positional args it accepts
/// (inspected once, on the Python side, at registration — ledcube-py-spec §4.1).
type Hook = (Py<PyAny>, u8);

/// The registration handed from `_run` to `PyApp::init` via [`PENDING`].
///
/// Only the fields the loop needs at `init` time live here; the manifest-shaped
/// metadata (display_name/version/category/fps/requires/catalog) is read straight
/// off the Python `App` into [`AppInfo`] by [`crate::emit::build_appinfo`].
struct Pending {
    name: String,
    /// The runtime-declared parameter specs (§4.4).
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

/// The cubekit app backed by Python callables.
struct PyApp {
    pixels: Py<PyArray3<u8>>,
    state: Py<PyAny>,
    /// The `ctx` handed to `init`, reused for the lifecycle hooks (§4.3).
    ctx: Py<PyCtx>,
    frame: Hook,
    on_pause: Option<Hook>,
    on_resume: Option<Hook>,
    on_stop: Option<Hook>,
    /// The `ctx.set_fps` cell, drained after `init`/hooks to retune the live loop.
    fps: Arc<Mutex<Option<f32>>>,
    /// `LEDCUBE_FRAME_TAP` sink: one `"<frame_index> <crc32-hex>"` line per frame.
    tap: Option<RefCell<File>>,
    /// `LEDCUBE_MAX_FRAMES` test hook: clean exit after this many frames.
    max_frames: Option<u64>,
    /// App name — the persistence key for the max-frames clean-shutdown flush.
    name: String,
    /// The live parameter store, held so the max-frames exit path can persist.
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
    /// as [`cubekit::app::run_with_backend_seeded`]'s teardown does (the
    /// `LEDCUBE_MAX_FRAMES` exit bypasses that teardown).
    fn flush_params(&self) {
        let path = cubekit::persistence::xdg_config_path(&self.name);
        let _ = cubekit::persistence::save_params(&path, &self.store.snapshot().params);
    }

    /// Drain a pending `ctx.set_fps` onto the live cubekit `Ctx` (§4.3). The Rust
    /// `Ctx` is only reachable from `init` and the lifecycle hooks, so the frame
    /// callback cannot set fps directly — it stashes the value in the shared cell
    /// and this applies it on the next hook edge / right after `init`.
    fn apply_pending_fps(&self, ctx: &mut Ctx<DynParams>) {
        if let Some(v) = self.fps.lock().expect("fps cell poisoned").take() {
            ctx.set_fps(v);
        }
    }
}

/// Replay the queued Rust-side draw ops onto the strip in call order, on top of
/// the already-converted shadow buffer (ledcube-py-spec §6#3).
fn replay(f: &mut Frame<DynParams>, queue: Vec<DrawCmd>) {
    for cmd in queue {
        match cmd {
            DrawCmd::Splat3 { points, color, radius } => {
                for p in points {
                    f.splat_3d(p, color, radius);
                }
            }
            DrawCmd::Set3 { points, color } => {
                for p in points {
                    f.set_pixel_3d(p, color);
                }
            }
            DrawCmd::Line3 { a, b, color } => f.line_3d(a, b, color),
            DrawCmd::Text { face, s, x, y, color, font, center } => {
                let mut fv = f.face(face);
                if center {
                    let _ = text::draw_centered(&mut fv, &s, y, color, font);
                } else {
                    let _ = text::draw(&mut fv, &s, Point::new(x, y), color, font);
                }
            }
        }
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

        let fps_cell: Arc<Mutex<Option<f32>>> = Arc::new(Mutex::new(None));

        let app = Python::with_gil(|py| -> anyhow::Result<Self> {
            // The persistent zero-copy shadow buffer (RGB888, row-major).
            let pixels = PyArray3::<u8>::zeros(py, [STRIP_H, STRIP_W, 3], false).unbind();

            // The ctx handed to init + the lifecycle hooks (§4.3).
            let ctx_obj = PyCtx::build(
                py,
                store.clone(),
                &pending.specs,
                pending.name.clone(),
                fps_cell.clone(),
            )
            .map_err(|e| {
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
                fps: fps_cell,
                tap,
                max_frames,
                name: pending.name.clone(),
                store,
            })
        })?;

        // Honour any `ctx.set_fps` made during `init` before the first frame.
        app.apply_pending_fps(ctx_rust);
        Ok(app)
    }

    fn frame(&mut self, f: &mut Frame<Self::Params>) {
        let dt = f.dt().as_secs_f64();
        let dt_raw = f.dt_raw().as_secs_f64();
        let elapsed = f.elapsed().as_secs_f64();
        let frame_index = f.frame_index();

        // Snapshot the params/input/IMU out of the borrowed frame before the GIL
        // section (they borrow `f`, which cannot cross into Python).
        let params_snapshot = PyFrameParams::from_dyn(f.params());
        let joy_snaps: Vec<JoystickSnap> = (0..cubekit::input::MAX_PLAYERS as u8)
            .map(|n| JoystickSnap::capture(f.joystick(n)))
            .collect();
        let imu_snap = ImuSnap::capture(&f.imu());

        // 1. Run the Python frame callback, convert the shadow buffer into the
        //    strip, and take the queued draw ops + toasts out — all under the GIL.
        let (queue, toasts) = Python::with_gil(|py| {
            let params_obj = match Bound::new(py, params_snapshot) {
                Ok(o) => o.unbind(),
                Err(e) => self.die(py, &e),
            };
            let imu_obj = match Py::new(py, PyImu::new(imu_snap)) {
                Ok(o) => o,
                Err(e) => self.die(py, &e),
            };
            let players: Vec<Py<PyJoystick>> = match joy_snaps
                .into_iter()
                .map(|s| Py::new(py, PyJoystick::new(s)))
                .collect::<PyResult<_>>()
            {
                Ok(v) => v,
                Err(e) => self.die(py, &e),
            };

            let frame = PyFrame::new(
                self.pixels.clone_ref(py),
                dt,
                dt_raw,
                elapsed,
                frame_index,
                params_obj,
                imu_obj,
                players,
            );
            let frame_obj = match Bound::new(py, frame) {
                Ok(o) => o,
                Err(e) => self.die(py, &e),
            };

            let (cb, nargs) = &self.frame;
            let res = if *nargs >= 2 {
                cb.bind(py).call1((frame_obj.as_any(), self.state.bind(py)))
            } else {
                cb.bind(py).call1((frame_obj.as_any(),))
            };
            if let Err(e) = res {
                self.die(py, &e);
            }

            // Shadow RGB888 -> strip Rgb565 (the base layer, §6#3).
            let ro = self.pixels.bind(py).readonly();
            match ro.as_slice() {
                Ok(src) => buffer::shadow_to_strip(src, f.pixels_mut()),
                Err(e) => eprintln!("ledcube: shadow buffer not contiguous: {e}"),
            }

            // Drain the queued draw ops + toasts to replay after the GIL section.
            let pf = frame_obj.borrow();
            let queue = std::mem::take(&mut *pf.queue.borrow_mut());
            let toasts = std::mem::take(&mut *pf.toasts.borrow_mut());
            (queue, toasts)
        });

        // 2. Replay the Rust-side draw ops over the base, then enqueue toasts
        //    (composited last, by the loop). No GIL needed.
        replay(f, queue);
        for t in toasts {
            f.toast(t);
        }

        // 3. Present-side debug/test hooks.
        if self.tap.is_some() || self.max_frames.is_some() {
            let crc = buffer::strip_crc32(f.pixels_mut());
            if let Some(tap) = &self.tap {
                let mut fh = tap.borrow_mut();
                let _ = writeln!(fh, "{frame_index} {crc:08x}");
                let _ = fh.flush();
            }
            if let Some(max) = self.max_frames {
                if frame_index + 1 >= max {
                    self.flush_params();
                    let _ = std::fs::remove_file(cubekit::adminsock::socket_path(&self.name));
                    std::process::exit(0);
                }
            }
        }
    }

    fn on_pause(&mut self, ctx: &mut Ctx<Self::Params>, _causes: cubekit::runtime::PauseCauses) {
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
        self.apply_pending_fps(ctx);
    }

    fn on_resume(&mut self, ctx: &mut Ctx<Self::Params>) {
        if let Some((cb, nargs)) = &self.on_resume {
            Python::with_gil(|py| {
                let args = [
                    self.ctx.bind(py).clone().into_any(),
                    self.state.bind(py).clone(),
                ];
                call_truncated(py, cb, *nargs, &args);
            });
        }
        self.apply_pending_fps(ctx);
    }

    fn on_stop(&mut self, ctx: &mut Ctx<Self::Params>) {
        if let Some((cb, nargs)) = &self.on_stop {
            Python::with_gil(|py| {
                let args = [
                    self.ctx.bind(py).clone().into_any(),
                    self.state.bind(py).clone(),
                ];
                call_truncated(py, cb, *nargs, &args);
            });
        }
        self.apply_pending_fps(ctx);
        self.flush_tap();
    }
}

impl PyApp {
    /// Print a Python error to stderr (journal), flush the tap, and exit nonzero
    /// so systemd's `Restart=` applies (ledcube-py-spec §3). Never returns.
    fn die(&self, py: Python<'_>, e: &PyErr) -> ! {
        e.print(py);
        self.flush_tap();
        std::process::exit(1);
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
/// callables and drives the cubekit main loop (backend chosen from the
/// environment) to completion. One app per process: a second call raises.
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

    let frame = read_hook(app, "_frame")?
        .ok_or_else(|| PyValueError::new_err("ledcube: an @app.frame hook is required"))?;

    let (specs, schema_version) = crate::pyparams::build_specs(app)?;
    let seed = if specs.is_empty() {
        DynParams::default()
    } else {
        DynParams::new(specs.clone(), schema_version)
    };

    let pending = Pending {
        name,
        specs,
        init: read_hook(app, "_init")?,
        frame,
        on_pause: read_hook(app, "_on_pause")?,
        on_resume: read_hook(app, "_on_resume")?,
        on_stop: read_hook(app, "_on_stop")?,
    };

    // Build the AppInfo from the same marshal the emit path uses, so the running
    // app declares exactly the requires/catalog metadata its manifest ships
    // (ledcube-py-spec §8.2). Its &'static fields are once-per-process leaks —
    // accepted for a process that runs exactly one app.
    let info = crate::emit::build_appinfo(app)?;

    *PENDING.lock().expect("PENDING poisoned") = Some(pending);

    // Release the GIL for the whole loop; PyApp re-acquires it per callback.
    let result = py.allow_threads(|| run_selected_backend(info, seed));
    result.map_err(PyRuntimeError::new_err)
}

/// Select the backend from the environment (cubekit-spec §4) and run the seeded
/// loop. Mirrors cubekit's `run_app` selection, but seeds the `DynParams` store
/// and only compiles in the transports this wheel carries (`fallback` + `remote`;
/// `local` is added in the aarch64 deb, ledcube-py-spec §8.1).
fn run_selected_backend(info: AppInfo, seed: DynParams) -> Result<(), String> {
    use cubekit::backend::{select_backend, BackendKind};

    let backend_env = std::env::var("CUBE_BACKEND").ok();
    let host = std::env::var("CUBE_HOST").ok();
    let frame_host = std::env::var("CUBE_FRAME_HOST").ok();
    let ctl_exists = std::path::Path::new("/run/cube/ctl").exists();

    let kind = select_backend(
        backend_env.as_deref(),
        host.as_deref(),
        frame_host.as_deref(),
        ctl_exists,
    )
    .map_err(|e| format!("ledcube: backend selection: {e}"))?;

    // Each arm is gated by the ledcube feature that pulled the cubekit transport
    // in (ledcube-py-spec §8.1): the dev wheel carries `fallback` + `remote`; the
    // aarch64 deb carries `local` only. A backend the build omitted is a clear
    // runtime error, never a link error.
    match kind {
        BackendKind::Fallback => {
            #[cfg(feature = "fallback")]
            {
                let backend = cubekit::backend::fallback::FallbackBackend::new(info.display_name)
                    .map_err(|e| format!("ledcube: cannot open the fallback window: {e}"))?;
                run_with_backend_seeded::<PyApp, _>(info, backend, seed)
                    .map_err(|e| format!("ledcube: {e}"))
            }
            #[cfg(not(feature = "fallback"))]
            Err("ledcube: the 'fallback' dev window is not compiled into this build \
                 (this is the on-cube python3-ledcube deb — run under cubed, or use a \
                 dev install to get the window)"
                .to_owned())
        }
        BackendKind::Remote => {
            #[cfg(feature = "remote")]
            {
                let backend = cubekit::backend::remote::RemoteBackend::new(info.name)
                    .map_err(|e| format!("ledcube: cannot connect the remote backend: {e}"))?;
                run_with_backend_seeded::<PyApp, _>(info, backend, seed)
                    .map_err(|e| format!("ledcube: {e}"))
            }
            #[cfg(not(feature = "remote"))]
            Err("ledcube: the 'remote' backend is not compiled into this build \
                 (this is the on-cube python3-ledcube deb)"
                .to_owned())
        }
        BackendKind::Local => {
            #[cfg(feature = "local")]
            {
                let backend = cubekit::backend::local::LocalBackend::new(info.name)
                    .map_err(|e| format!("ledcube: cannot open the local backend: {e}"))?;
                run_with_backend_seeded::<PyApp, _>(info, backend, seed)
                    .map_err(|e| format!("ledcube: {e}"))
            }
            #[cfg(not(feature = "local"))]
            Err(
                "ledcube: the 'local' backend (on-cube, under cubed) is not compiled into this \
                 build — install the python3-ledcube deb on the Pi (ledcube-py-spec §8.1)"
                    .to_owned(),
            )
        }
    }
}

/// Register the app + frame surface into the `_native` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFrame>()?;
    m.add_class::<PyJoystick>()?;
    m.add_class::<PyImu>()?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    Ok(())
}
