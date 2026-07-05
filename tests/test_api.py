"""Pure-Python API tests — decorator registration, arity, error paths.

These never start the main loop (no window, no backend), so they run fast and
headless. The end-to-end loop test lives in ``test_e2e.py``.
"""

import warnings

import pytest

import ledcube


def test_frame_registration_and_arity():
    app = ledcube.App(name="t", fps=30)

    @app.frame
    def frame(f, state):
        pass

    assert app._frame is frame
    assert app._frame_nargs == 2


def test_frame_single_arg_arity():
    app = ledcube.App(name="t")

    @app.frame
    def frame(f):
        pass

    assert app._frame_nargs == 1


def test_init_registration_and_arity():
    app = ledcube.App(name="t")

    @app.init
    def init(ctx):
        return {"x": 1}

    assert app._init is init
    assert app._init_nargs == 1


def test_double_frame_hook_errors():
    app = ledcube.App(name="t")

    @app.frame
    def frame(f):
        pass

    with pytest.raises(RuntimeError):

        @app.frame
        def frame2(f):
            pass


def test_run_without_frame_errors():
    app = ledcube.App(name="t")
    with pytest.raises(RuntimeError):
        app.run()


def test_varargs_arity_is_many():
    app = ledcube.App(name="t")

    @app.frame
    def frame(*args):
        pass

    assert app._frame_nargs == 255


def test_bad_category_rejected():
    with pytest.raises(ValueError):
        ledcube.App(name="t", category="nonsense")


def test_requires_kwarg_warns_not_implemented():
    # requires/catalog feed the emitted manifest, deferred to packaging (M4).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ledcube.App(name="t", requires=object())
    assert any("M4" in str(w.message) for w in caught)


def test_params_kwarg_does_not_warn():
    class P(ledcube.Params, schema_version=1):
        x: int = ledcube.param(1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ledcube.App(name="t", params=P)
    assert not caught, [str(w.message) for w in caught]


def test_lifecycle_hooks_register():
    app = ledcube.App(name="t")

    @app.on_pause
    def on_pause(ctx, state, causes):
        pass

    @app.on_resume
    def on_resume(ctx, state):
        pass

    @app.on_stop
    def on_stop(ctx, state):
        pass

    assert app._on_pause_nargs == 3
    assert app._on_resume_nargs == 2
    assert app._on_stop_nargs == 2


def test_frame_type_exported():
    assert ledcube.Frame is not None
