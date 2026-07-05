"""ledcube — the Python SDK for LED Cube 2.0.

Decorator-first app model (ledcube-py-spec v1 §4.1). M2 adds the params
round-trip: a :class:`Params` subclass is introspected once at ``App(...)``
construction into a runtime schema handed to cubekit's ``DynParams`` (§4.4, §7.1),
so ``cubectl set`` / presets / persistence all work against a running Python app.

Draw with **vectorized numpy** over ``f.pixels`` (shape ``(64, 384, 3)``,
uint8). A per-pixel ``for y in range(64): for x in range(384)`` loop is ~100x
over the Pi frame budget — see the README's numpy contract.
"""

from __future__ import annotations

import enum
import inspect
from typing import Any, Callable, Optional

from . import _native
from . import noise, topo
from .topo import Face, FacePos
from .facegrid import FaceGrid

# Re-export the native types so ``isinstance(f, ledcube.Frame)`` works and the
# docs / apps can name them directly.
Frame = _native.Frame
Joystick = _native.Joystick
Imu = _native.Imu
Rng = _native.Rng
StepAccumulator = _native.StepAccumulator


class Button(str, enum.Enum):
    """The canonical controller buttons (ledcube-py-spec §4.2).

    A ``str`` subclass, so ``f.input.pressed(ledcube.Button.A)`` and
    ``f.input.pressed("a")`` are interchangeable — the enum's value *is* the
    lowercase string the binding maps onto cubekit's ``Button``.
    """

    A = "a"
    B = "b"
    X = "x"
    Y = "y"
    START = "start"
    SELECT = "select"
    SHOULDER_L = "shoulder_l"
    SHOULDER_R = "shoulder_r"
    TRIGGER_L = "trigger_l"
    TRIGGER_R = "trigger_r"
    STICK_L = "stick_l"
    STICK_R = "stick_r"
    DPAD_UP = "dpad_up"
    DPAD_DOWN = "dpad_down"
    DPAD_LEFT = "dpad_left"
    DPAD_RIGHT = "dpad_right"
    GUIDE = "guide"


__all__ = [
    "App",
    "Frame",
    "Params",
    "param",
    "Requires",
    "Button",
    "Face",
    "FacePos",
    "FaceGrid",
    "Joystick",
    "Imu",
    "Rng",
    "StepAccumulator",
    "noise",
    "topo",
]


# ── Requires ──────────────────────────────────────────────────────────────────


class Requires:
    """The capability requirements an app declares (manifest ``[requires]``,
    ledcube-py-spec §4.1).

    ``sensors`` and ``inputs`` are lists of lowercase tokens
    (``sensors=["imu"]``, ``inputs=["joystick"]``); ``network`` requests outbound
    network access. They feed the emitted ``manifest.toml`` (``python -m ledcube
    emit``) so ``cubed`` grants the app exactly what it asks for.
    """

    _INPUTS = ("joystick",)
    _SENSORS = ("imu",)

    def __init__(
        self,
        *,
        inputs: Optional[list] = None,
        sensors: Optional[list] = None,
        network: bool = False,
    ) -> None:
        self.inputs = [self._token("input", i, self._INPUTS) for i in (inputs or [])]
        self.sensors = [self._token("sensor", s, self._SENSORS) for s in (sensors or [])]
        self.network = bool(network)

    @staticmethod
    def _token(what: str, value: Any, allowed: tuple) -> str:
        if not isinstance(value, str):
            raise TypeError(f"Requires {what} must be a string, not {value!r}")
        if value not in allowed:
            raise ValueError(
                f"Requires: unknown {what} {value!r} (supported: {', '.join(allowed)})"
            )
        return value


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


# ── Params ──────────────────────────────────────────────────────────────────

_MISSING = object()

# The supported field types (ledcube-py-spec §4.4). ``str`` is the schema enum
# and *requires* ``choices=``; the numeric kinds accept ``min``/``max``/``step``.
_SUPPORTED_TYPES = ("int", "float", "bool", "str")


class _ParamField:
    """A parameter declaration produced by :func:`param`.

    Held as the class attribute of a :class:`Params` subclass until
    ``__init_subclass__`` introspects it into a runtime spec (§4.4).
    """

    __slots__ = (
        "default",
        "min",
        "max",
        "step",
        "choices",
        "group",
        "shareable",
        "read_only",
    )

    def __init__(
        self,
        default: Any,
        min: Any,
        max: Any,
        step: Any,
        choices: Any,
        group: Any,
        shareable: Any,
        read_only: Any,
    ) -> None:
        self.default = default
        self.min = min
        self.max = max
        self.step = step
        self.choices = choices
        self.group = group
        self.shareable = shareable
        self.read_only = read_only

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ledcube.param(default={self.default!r})"


def param(
    default: Any = _MISSING,
    *,
    min: Any = None,
    max: Any = None,
    step: Any = None,
    choices: Any = None,
    group: Optional[str] = None,
    shareable: Optional[bool] = None,
    read_only: Optional[bool] = None,
) -> _ParamField:
    """Declare one parameter field on a :class:`Params` subclass (§4.4).

    ``default`` is required and typed by the field's annotation: ``int`` /
    ``float`` accept ``min`` / ``max`` / ``step``; ``str`` is the schema enum and
    requires ``choices=[...]``; ``bool`` takes none of those.
    """
    if default is _MISSING:
        raise ValueError(
            "ledcube.param() requires a default value as its first argument"
        )
    return _ParamField(default, min, max, step, choices, group, shareable, read_only)


def _type_name(ann: Any) -> Optional[str]:
    """The declared type's name, tolerating stringized annotations (PEP 563)."""
    if isinstance(ann, str):
        return ann
    return getattr(ann, "__name__", None)


def _build_spec(name: str, ann: Any, field: _ParamField) -> tuple:
    """Introspect one annotated ``param(...)`` field into a wire spec tuple.

    Returns ``(key, kind, default, min, max, step, choices, group, shareable,
    read_only)`` where ``kind`` is ``"int"|"float"|"bool"|"enum"`` and the
    numeric fields are already coerced to the kind's Python type. Raises
    ``ValueError`` with a clear message on any bad declaration.
    """
    tname = _type_name(ann)
    if tname not in _SUPPORTED_TYPES:
        raise ValueError(
            f"param {name!r}: unsupported type {ann!r}; declare it as "
            f"int, float, bool, or str (with choices=[...])"
        )

    has_min = field.min is not None
    has_max = field.max is not None

    # ── choices are enum-only ────────────────────────────────────────────────
    if tname != "str" and field.choices is not None:
        raise ValueError(
            f"param {name!r}: choices=[...] is only valid on a str (enum) "
            f"parameter, not {tname}"
        )
    if tname in ("bool", "str") and (has_min or has_max or field.step is not None):
        raise ValueError(
            f"param {name!r}: min/max/step are only valid on int or float "
            f"parameters, not {tname}"
        )

    shareable = bool(field.shareable) if field.shareable is not None else False
    read_only = bool(field.read_only) if field.read_only is not None else False
    group = field.group

    if tname == "bool":
        if not isinstance(field.default, bool):
            raise ValueError(
                f"param {name!r}: bool default must be True or False, "
                f"not {field.default!r}"
            )
        return (name, "bool", field.default, None, None, None, None, group,
                shareable, read_only)

    if tname == "str":
        choices = field.choices
        if not choices:
            raise ValueError(
                f"param {name!r}: a str (enum) parameter requires a non-empty "
                f"choices=[...] list"
            )
        if not isinstance(choices, (list, tuple)) or not all(
            isinstance(c, str) for c in choices
        ):
            raise ValueError(
                f"param {name!r}: choices must be a list of strings, got {choices!r}"
            )
        if not isinstance(field.default, str):
            raise ValueError(
                f"param {name!r}: enum default must be a string, not "
                f"{field.default!r}"
            )
        if field.default not in choices:
            raise ValueError(
                f"param {name!r}: default {field.default!r} is not one of "
                f"choices {list(choices)!r}"
            )
        return (name, "enum", field.default, None, None, None, list(choices),
                group, shareable, read_only)

    # ── numeric: int | float ─────────────────────────────────────────────────
    if tname == "int":
        cast: Callable[[Any], Any] = _as_int
        kind = "int"
    else:
        cast = _as_float
        kind = "float"

    default = cast(name, "default", field.default)
    minv = cast(name, "min", field.min) if has_min else None
    maxv = cast(name, "max", field.max) if has_max else None
    stepv = cast(name, "step", field.step) if field.step is not None else None
    if minv is not None and maxv is not None and minv > maxv:
        raise ValueError(
            f"param {name!r}: min ({minv}) is greater than max ({maxv})"
        )
    return (name, kind, default, minv, maxv, stepv, None, group, shareable,
            read_only)


def _as_int(name: str, what: str, value: Any) -> int:
    """Validate ``value`` is an int (not a bool) for parameter ``name``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"param {name!r}: {what} must be an int, not {value!r}"
        )
    return value


def _as_float(name: str, what: str, value: Any) -> float:
    """Validate/coerce ``value`` to a float for parameter ``name``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"param {name!r}: {what} must be a float, not {value!r}"
        )
    return float(value)


class Params:
    """Base class for a runtime-declared parameter set (ledcube-py-spec §4.4).

    Subclass with a ``schema_version`` keyword and declare fields as annotated
    :func:`param` assignments::

        class MyParams(ledcube.Params, schema_version=1):
            speed: float = ledcube.param(1.0, min=0.1, max=5.0)
            palette: str = ledcube.param("warm", choices=["warm", "cool", "mono"])

    The subclass is introspected **once**, at class-creation time, into
    ``cls._specs`` (the wire spec list handed to cubekit's ``DynParams``). It is
    never instantiated — it is a schema declaration, not a data object.
    """

    _specs: list = []
    _schema_version: int = 0

    def __init_subclass__(cls, *, schema_version: int, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if isinstance(schema_version, bool) or not isinstance(schema_version, int):
            raise ValueError("schema_version must be an int")
        if schema_version < 0:
            raise ValueError("schema_version must be non-negative")
        cls._schema_version = schema_version

        annotations = cls.__dict__.get("__annotations__", {})
        specs = []
        seen = set()
        for name, ann in annotations.items():
            if name not in cls.__dict__ or not isinstance(
                cls.__dict__[name], _ParamField
            ):
                raise ValueError(
                    f"param {name!r} has no default — declare it with "
                    f"{name}: <type> = ledcube.param(...)"
                )
            specs.append(_build_spec(name, ann, cls.__dict__[name]))
            seen.add(name)

        # A `param(...)` assigned without a type annotation cannot be typed.
        for name, value in cls.__dict__.items():
            if isinstance(value, _ParamField) and name not in seen:
                raise ValueError(
                    f"param {name!r} needs a type annotation "
                    f"({name}: <type> = ledcube.param(...))"
                )

        cls._specs = specs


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

        # ── requires + catalog metadata (§4.1, §8.2) ──────────────────────────
        # Normalized into flat attributes the native emit/run marshal reads
        # (`_requires_*`, `_accent`, …), so `python -m ledcube emit` produces the
        # same manifest cubed would expect from a Rust app.
        if requires is None:
            requires = Requires()
        elif not isinstance(requires, Requires):
            raise TypeError(
                "requires= must be a ledcube.Requires (see ledcube-py-spec §4.1), "
                "not " + repr(requires)
            )
        self.requires = requires
        self._requires_inputs = list(requires.inputs)
        self._requires_sensors = list(requires.sensors)
        self._requires_network = requires.network

        known = {"accent", "description", "preview", "players", "idle_blank"}
        unknown = set(catalog) - known
        if unknown:
            raise TypeError(
                "App() got unexpected catalog metadata "
                f"{sorted(unknown)!r}; supported: {sorted(known)!r}"
            )
        self._accent = self._opt_str("accent", catalog.get("accent"))
        self._description = self._opt_str("description", catalog.get("description"))
        self._preview = self._opt_str("preview", catalog.get("preview"))
        self._players = self._players_tuple(catalog.get("players"))
        self._idle_blank = bool(catalog.get("idle_blank", False))

        self.params_cls = None
        self._schema_version = 0
        self._param_specs: list = []
        if params is not None:
            if not (isinstance(params, type) and issubclass(params, Params)):
                raise TypeError(
                    "params= must be a ledcube.Params subclass (see "
                    "ledcube-py-spec §4.4), not " + repr(params)
                )
            self.params_cls = params
            self._schema_version = params._schema_version
            self._param_specs = list(params._specs)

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

    # ── metadata normalization ───────────────────────────────────────────────

    @staticmethod
    def _opt_str(what: str, value: Any) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError(f"App() {what}= must be a string, not {value!r}")
        return value

    @staticmethod
    def _players_tuple(value: Any) -> Optional[tuple]:
        if value is None:
            return None
        if (
            not isinstance(value, (tuple, list))
            or len(value) != 2
            or any(isinstance(n, bool) or not isinstance(n, int) for n in value)
        ):
            raise TypeError(
                "App() players= must be a (min, max) pair of ints, "
                f"not {value!r}"
            )
        lo, hi = int(value[0]), int(value[1])
        if lo < 1 or lo > hi:
            raise ValueError(
                f"App() players=({lo}, {hi}) must satisfy 1 <= min <= max"
            )
        return (lo, hi)

    # ── metadata emission (§8.2) ─────────────────────────────────────────────

    def emit_manifest(self) -> str:
        """Render this app's ``manifest.toml`` via cubekit's emitter (§8.2)."""
        return _native._emit_manifest(self)

    def emit_schema(self) -> str:
        """Render this app's ``schema.toml`` via cubekit's emitter (§8.2)."""
        return _native._emit_schema(self)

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
