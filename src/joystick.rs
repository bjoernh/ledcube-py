//! The per-frame joystick surface (ledcube-py-spec §4.2): `f.input` (player 0)
//! and `f.joystick(n)`.
//!
//! A [`PyJoystick`] holds an owned *snapshot* of one player's [`Joystick`] taken
//! before the Python callback runs — the live `Joystick` borrows the cubekit
//! `Frame`, which cannot cross the GIL, so every value an app might query
//! (`pressed`/`just_pressed`/`just_released` per button, each axis, the folded
//! dpad, connection state) is captured up front by calling the accessors once.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use cubekit::input::Joystick;

use crate::convert::{axis_index, button_index, input_dir_name, name_of, AXES, BUTTONS};

/// An owned, frame-coherent snapshot of one player's joystick.
#[derive(Clone)]
pub struct JoystickSnap {
    connected: bool,
    pressed: [bool; BUTTONS.len()],
    just_pressed: [bool; BUTTONS.len()],
    just_released: [bool; BUTTONS.len()],
    axes: [f32; AXES.len()],
    dpad: Option<&'static str>,
}

impl JoystickSnap {
    /// Capture the current state of `j` by querying every accessor once.
    #[must_use]
    pub fn capture(j: &Joystick) -> Self {
        let mut pressed = [false; BUTTONS.len()];
        let mut just_pressed = [false; BUTTONS.len()];
        let mut just_released = [false; BUTTONS.len()];
        for (i, (btn, _)) in BUTTONS.iter().enumerate() {
            pressed[i] = j.pressed(*btn);
            just_pressed[i] = j.just_pressed(*btn);
            just_released[i] = j.just_released(*btn);
        }
        let mut axes = [0.0f32; AXES.len()];
        for (i, (ax, _)) in AXES.iter().enumerate() {
            axes[i] = j.axis(*ax);
        }
        Self {
            connected: j.connected(),
            pressed,
            just_pressed,
            just_released,
            axes,
            dpad: j.dpad().map(input_dir_name),
        }
    }
}

/// A player's joystick for one frame (ledcube-py-spec §4.2). String-keyed, with a
/// `ledcube.Button` enum also accepted; an unknown button/axis name raises rather
/// than silently returning `False`/`0.0`.
#[pyclass(name = "Joystick")]
pub struct PyJoystick {
    snap: JoystickSnap,
}

impl PyJoystick {
    /// Wrap a snapshot.
    #[must_use]
    pub fn new(snap: JoystickSnap) -> Self {
        Self { snap }
    }
}

/// Resolve a button argument to its snapshot slot, or raise on an unknown name.
fn button_slot(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    let name = name_of(obj)?;
    button_index(&name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown button {name:?}")))
}

#[pymethods]
impl PyJoystick {
    /// Whether `button` is currently held.
    fn pressed(&self, button: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.snap.pressed[button_slot(button)?])
    }

    /// Whether `button` went down this frame (edge).
    fn just_pressed(&self, button: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.snap.just_pressed[button_slot(button)?])
    }

    /// Whether `button` went up this frame (edge).
    fn just_released(&self, button: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.snap.just_released[button_slot(button)?])
    }

    /// The deadzoned value of `axis` in `-1.0..=1.0`. Raises on an unknown name.
    fn axis(&self, axis: &Bound<'_, PyAny>) -> PyResult<f32> {
        let name = name_of(axis)?;
        let i = axis_index(&name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown axis {name:?}")))?;
        Ok(self.snap.axes[i])
    }

    /// The folded dpad direction (`"up" | "down" | "left" | "right"`) or `None`.
    fn dpad(&self) -> Option<&'static str> {
        self.snap.dpad
    }

    /// Whether a device is connected (hot-plug edges, §4.2).
    #[getter]
    fn connected(&self) -> bool {
        self.snap.connected
    }
}
