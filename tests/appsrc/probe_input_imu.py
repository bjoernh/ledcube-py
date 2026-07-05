"""Probe app: assert the input + IMU frame surface shape with no pad / no device.

Runs one frame under the fallback backend (LEDCUBE_MAX_FRAMES=1). Any failed
assertion raises in the frame callback, which the binding turns into a nonzero
exit — the pytest wrapper asserts returncode 0.
"""

import numpy as np

import ledcube

app = ledcube.App(name="probe_input_imu", fps=30)


def _raises_value_error(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    return False


@app.frame
def frame(f):
    j = f.input
    assert j.connected is False, "no pad → not connected"
    assert j.pressed("a") is False
    assert j.just_pressed("start") is False
    assert j.just_released("b") is False
    assert j.axis("left_x") == 0.0
    assert j.dpad() is None
    # A ledcube.Button enum is accepted, same as the string.
    assert j.pressed(ledcube.Button.A) is False
    # Unknown button / axis names raise, never silently return False/0.0.
    assert _raises_value_error(j.pressed, "bogus"), "unknown button must raise"
    assert _raises_value_error(j.pressed, "aa"), "unknown button must raise"
    assert _raises_value_error(j.axis, "nope"), "unknown axis must raise"
    # Multi-player seats exist and are also unconnected.
    assert f.joystick(3).connected is False

    imu = f.imu
    assert imu.available is False, "no device → fallback"
    g = imu.gravity
    assert g.shape == (3,), g.shape
    assert g.dtype == np.float32, g.dtype
    # Fallback gravity is the unit downward vector (0, 0, -1) (cubekit ImuState).
    assert abs(g[0]) < 1e-6 and abs(g[1]) < 1e-6 and abs(g[2] + 1.0) < 1e-6, tuple(g)
    assert imu.up_face == "front", imu.up_face
    assert imu.shake == 0.0


if __name__ == "__main__":
    app.run()
