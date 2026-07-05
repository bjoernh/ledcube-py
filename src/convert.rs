//! Shared FFI marshalling for the frame surface (ledcube-py-spec §4.2): colour,
//! face/direction names, world-point batches, fonts and toast priorities. Kept in
//! one place so `frame`, `joystick` and the helper re-exports agree on exactly how
//! a Python `("a",…)` / `(r,g,b)` / `(N,3)` value maps onto cubekit's types.

use embedded_graphics::pixelcolor::raw::RawU16;
use embedded_graphics::pixelcolor::Rgb565;
use glam::Vec3;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use cubekit::input::{Axis, Button, Dir as InputDir};
use cubekit::render::{Font, Priority};
use cubekit::topo::{Dir, Face};

use crate::buffer::rgb888_to_rgb565;

/// The canonical controller buttons, paired with their lowercase Python names
/// (ledcube-py-spec §4.2). The index into this table is the snapshot slot used by
/// [`crate::joystick`].
pub const BUTTONS: [(Button, &str); 17] = [
    (Button::A, "a"),
    (Button::B, "b"),
    (Button::X, "x"),
    (Button::Y, "y"),
    (Button::ShoulderLeft, "shoulder_l"),
    (Button::ShoulderRight, "shoulder_r"),
    (Button::TriggerLeft, "trigger_l"),
    (Button::TriggerRight, "trigger_r"),
    (Button::StickLeft, "stick_l"),
    (Button::StickRight, "stick_r"),
    (Button::DPadUp, "dpad_up"),
    (Button::DPadDown, "dpad_down"),
    (Button::DPadLeft, "dpad_left"),
    (Button::DPadRight, "dpad_right"),
    (Button::Start, "start"),
    (Button::Select, "select"),
    (Button::Guide, "guide"),
];

/// The analog axes, paired with their lowercase Python names (§4.2).
pub const AXES: [(Axis, &str); 6] = [
    (Axis::LeftX, "left_x"),
    (Axis::LeftY, "left_y"),
    (Axis::RightX, "right_x"),
    (Axis::RightY, "right_y"),
    (Axis::TriggerLeftAnalog, "trigger_l"),
    (Axis::TriggerRightAnalog, "trigger_r"),
];

/// The snapshot slot of button `name`, or `None` for an unknown name.
#[must_use]
pub fn button_index(name: &str) -> Option<usize> {
    BUTTONS.iter().position(|(_, n)| *n == name)
}

/// The snapshot slot of axis `name`, or `None` for an unknown name.
#[must_use]
pub fn axis_index(name: &str) -> Option<usize> {
    AXES.iter().position(|(_, n)| *n == name)
}

/// Extract a lowercase name from either a `str` or a `ledcube.Button`/`Face`-style
/// enum (whose `.value` is the lowercase string). Anything else is an error.
pub fn name_of(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = obj.downcast::<PyString>() {
        return s.extract();
    }
    if let Ok(v) = obj.getattr("value") {
        if let Ok(s) = v.extract::<String>() {
            return Ok(s);
        }
    }
    Err(PyValueError::new_err(format!(
        "expected a name string or a ledcube enum, got {obj:?}"
    )))
}

/// One of the six faces from its lowercase name.
#[must_use]
pub fn face_from_name(s: &str) -> Option<Face> {
    Some(match s {
        "front" => Face::Front,
        "right" => Face::Right,
        "back" => Face::Back,
        "left" => Face::Left,
        "top" => Face::Top,
        "bottom" => Face::Bottom,
        _ => return None,
    })
}

/// The lowercase name of a face.
#[must_use]
pub fn face_name(f: Face) -> &'static str {
    match f {
        Face::Front => "front",
        Face::Right => "right",
        Face::Back => "back",
        Face::Left => "left",
        Face::Top => "top",
        Face::Bottom => "bottom",
    }
}

/// Resolve a face argument (a `str` or a `ledcube.Face`) to a [`Face`].
pub fn resolve_face(obj: &Bound<'_, PyAny>) -> PyResult<Face> {
    let name = name_of(obj)?;
    face_from_name(&name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown face {name:?}")))
}

/// A surface heading from its lowercase name.
#[must_use]
pub fn dir_from_name(s: &str) -> Option<Dir> {
    Some(match s {
        "up" => Dir::Up,
        "down" => Dir::Down,
        "left" => Dir::Left,
        "right" => Dir::Right,
        _ => return None,
    })
}

/// The lowercase name of a surface heading.
#[must_use]
pub fn dir_name(d: Dir) -> &'static str {
    match d {
        Dir::Up => "up",
        Dir::Down => "down",
        Dir::Left => "left",
        Dir::Right => "right",
    }
}

/// The lowercase name of an input (dpad) heading.
#[must_use]
pub fn input_dir_name(d: InputDir) -> &'static str {
    match d {
        InputDir::Up => "up",
        InputDir::Down => "down",
        InputDir::Left => "left",
        InputDir::Right => "right",
    }
}

/// Resolve a font selector (`"4x6" | "5x7" | "6x10" | "10x20"`) to a [`Font`].
pub fn resolve_font(s: &str) -> PyResult<Font> {
    Ok(match s {
        "4x6" => Font::F4x6,
        "5x7" => Font::F5x7,
        "6x10" => Font::F6x10,
        "10x20" => Font::F10x20,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown font {other:?} (expected \"4x6\", \"5x7\", \"6x10\" or \"10x20\")"
            )))
        }
    })
}

/// Resolve a toast priority name (`"low" | "normal" | "high"`) to a [`Priority`].
pub fn resolve_priority(s: &str) -> PyResult<Priority> {
    Ok(match s {
        "low" => Priority::Low,
        "normal" => Priority::Normal,
        "high" => Priority::High,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown toast priority {other:?} (expected \"low\", \"normal\" or \"high\")"
            )))
        }
    })
}

/// Parse a Python `(r, g, b)` (ints or floats, each clamped to `0..=255`) into an
/// RGB888 triple and the packed [`Rgb565`] the Rust drawing ops use.
pub fn parse_color(obj: &Bound<'_, PyAny>) -> PyResult<([u8; 3], Rgb565)> {
    let [r, g, b] = obj.extract::<[f64; 3]>().map_err(|_| {
        PyValueError::new_err("color must be a 3-tuple (r, g, b) of 0..=255 values")
    })?;
    let c = |v: f64| -> u8 { v.round().clamp(0.0, 255.0) as u8 };
    let rgb = [c(r), c(g), c(b)];
    let raw = rgb888_to_rgb565(rgb[0], rgb[1], rgb[2]);
    Ok((rgb, Rgb565::from(RawU16::new(raw))))
}

/// Parse a single world point: a `(x, y, z)` tuple/list or a length-3 ndarray.
pub fn parse_point(obj: &Bound<'_, PyAny>) -> PyResult<Vec3> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<f32>>() {
        let s = a.as_slice()?;
        if s.len() == 3 {
            return Ok(Vec3::new(s[0], s[1], s[2]));
        }
    }
    let [x, y, z] = obj
        .extract::<[f32; 3]>()
        .map_err(|_| PyValueError::new_err("point must be (x, y, z) of 3 floats"))?;
    Ok(Vec3::new(x, y, z))
}

/// Parse a batch of world points into `Vec<Vec3>` — an `(N, 3)` float32/float64
/// ndarray, a `(3,)` ndarray, a list of triples, or a single `(x, y, z)` tuple
/// (the last two forms are the "scalar/tuple for single" convenience, §4.2).
///
/// The returned `bool` is `true` when the input was a *single* point (a `(3,)`
/// array or a bare triple), so the noise helpers can return a scalar instead of a
/// length-1 array.
pub fn parse_points(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<Vec3>, bool)> {
    // (N, 3) ndarray — the batched fast path.
    if let Ok(a) = obj.extract::<PyReadonlyArray2<f32>>() {
        return rows_from_array(a.as_array());
    }
    if let Ok(a) = obj.extract::<PyReadonlyArray2<f64>>() {
        return rows_from_array(a.as_array().mapv(|v| v as f32).view());
    }
    // (3,) ndarray — a single point.
    if let Ok(a) = obj.extract::<PyReadonlyArray1<f32>>() {
        let s = a.as_slice()?;
        if s.len() == 3 {
            return Ok((vec![Vec3::new(s[0], s[1], s[2])], true));
        }
        return Err(PyValueError::new_err(format!(
            "a 1-D point array must have length 3, got {}",
            s.len()
        )));
    }
    // A list of triples.
    if let Ok(v) = obj.extract::<Vec<[f32; 3]>>() {
        return Ok((v.into_iter().map(|p| Vec3::new(p[0], p[1], p[2])).collect(), false));
    }
    // A single bare triple.
    if let Ok([x, y, z]) = obj.extract::<[f32; 3]>() {
        return Ok((vec![Vec3::new(x, y, z)], true));
    }
    Err(PyValueError::new_err(
        "points must be an (N, 3) float32 ndarray, a (3,) point, or a list of (x, y, z)",
    ))
}

/// Collect the rows of an `(N, 3)` ndarray view into `Vec<Vec3>`.
fn rows_from_array(a: numpy::ndarray::ArrayView2<'_, f32>) -> PyResult<(Vec<Vec3>, bool)> {
    if a.ncols() != 3 {
        return Err(PyValueError::new_err(format!(
            "points array must be (N, 3), got (…, {})",
            a.ncols()
        )));
    }
    let out = a.rows().into_iter().map(|r| Vec3::new(r[0], r[1], r[2])).collect();
    Ok((out, false))
}
