"""ledcube — the Python SDK for LED Cube 2.0.

Decorator-first app model (ledcube-py-spec v1 §4.1). M1 walking skeleton:
``App`` + ``@app.frame`` + ``f.pixels`` numpy composition on the fallback
backend. Params, input, IMU, text, 3D drawing and the remote/local backends
arrive in later milestones.

Draw with **vectorized numpy** over ``f.pixels`` (shape ``(64, 384, 3)``,
uint8). A per-pixel ``for y in range(64): for x in range(384)`` loop is ~100x
over the Pi frame budget — see the README's numpy contract.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Callable, Optional

from . import _native

# Re-export the native per-frame type so ``isinstance(f, ledcube.Frame)`` works
# and the docs can point at it.
Frame = _native.Frame

__all__ = ["App", "Frame"]


def _count_positional(fn: Callable[..., Any]) -> int:
    """Number of positional parameters ``fn`` accepts.

    ``*args`` counts as "many" (255) so a hook declared ``def frame(*a)`` gets
    every available argument. Inspected once, at registration (§4.1).
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # Builtins without an introspectable signature: assume it takes what we
        # offer.
        return 255
    n = 0
    for p in sig.parameters.values():
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            n += 1
        elif p.kind == p.VAR_POSITIONAL:
            return 255
    return n


class App:
    """A cubekit application authored in Python.

    Construct once, register hooks with the ``@app.init`` / ``@app.frame`` /
    ``@app.on_pause`` / ``@app.on_resume`` / ``@app.on_stop`` decorators, then
    call :meth:`run`.
    """

    def __init__(
        self,
        name: str,
        *,
        display_name: Optional[str] = None,
        version: str = "0.0.0",
        category: str = "animation",
        fps: float = 30.0,
        params: Any = None,
        requires: Any = None,
        **catalog: Any,
    ) -> None:
        self.name = name
        self.display_name = display_name if display_name is not None else name
        self.version = version
        if category not in ("animation", "game", "info"):
            raise ValueError(
                f"category must be 'animation', 'game' or 'info', not {category!r}"
            )
        self.category = category
        self.fps = float(fps)

        # M1 accepts-and-ignores the params/requires/catalog surface (§9): the
        # loop runs with an empty DynParams. M2 wires params round-trip.
        if params is not None or requires is not None or catalog:
            warnings.warn(
                "ledcube M1: params/requires/catalog metadata are not wired yet "
                "(NotImplemented) — they are ignored until M2/M3.",
                stacklevel=2,
            )

        self._init: Optional[Callable[..., Any]] = None
        self._init_nargs = 0
        self._frame: Optional[Callable[..., Any]] = None
        self._frame_nargs = 0
        self._on_pause: Optional[Callable[..., Any]] = None
        self._on_pause_nargs = 0
        self._on_resume: Optional[Callable[..., Any]] = None
        self._on_resume_nargs = 0
        self._on_stop: Optional[Callable[..., Any]] = None
        self._on_stop_nargs = 0

    # ── hook registration ────────────────────────────────────────────────────

    def init(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Register the one-shot ``init(ctx) -> state`` hook (optional).

        Its return value is the app state, threaded as the second argument into
        ``frame`` (and the lifecycle hooks) when their arity accepts it.
        """
        self._init = fn
        self._init_nargs = _count_positional(fn)
        return fn

    def frame(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Register the per-frame hook (required): ``frame(f)`` or ``frame(f, state)``."""
        if self._frame is not None:
            raise RuntimeError("ledcube: @app.frame is already registered")
        self._frame = fn
        self._frame_nargs = _count_positional(fn)
        return fn

    def on_pause(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Register ``on_pause(ctx, state, causes)`` (optional)."""
        self._on_pause = fn
        self._on_pause_nargs = _count_positional(fn)
        return fn

    def on_resume(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Register ``on_resume(ctx, state)`` (optional)."""
        self._on_resume = fn
        self._on_resume_nargs = _count_positional(fn)
        return fn

    def on_stop(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Register ``on_stop(ctx, state)`` (optional)."""
        self._on_stop = fn
        self._on_stop_nargs = _count_positional(fn)
        return fn

    # ── run ──────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Run the app to completion on the fallback backend.

        Blocks until the dev window closes, an uncaught exception stops the loop,
        or ``LEDCUBE_MAX_FRAMES`` is reached. One app per process.
        """
        if self._frame is None:
            raise RuntimeError("ledcube: no @app.frame hook registered")
        _native._run(self)
