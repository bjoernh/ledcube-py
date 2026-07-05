"""Cube topology helpers (ledcube-py-spec §4.4) — ``ledcube.topo``.

Thin wrappers over cubekit's ``topo`` hoist, so a Python app and a Rust app
walk the six-face surface with the same geometry. A :data:`FacePos` is a plain
``(face, x, y)`` named tuple; :func:`step` carries it across face edges,
rotating both position and heading.
"""

from __future__ import annotations

import enum
from collections import namedtuple

from . import _native

#: The six faces in canonical (index) order — ``front=0 … bottom=5``.
FACES = ("front", "right", "back", "left", "top", "bottom")


class Face(str, enum.Enum):
    """One of the cube's six faces (a ``str`` subclass; the value is the name)."""

    FRONT = "front"
    RIGHT = "right"
    BACK = "back"
    LEFT = "left"
    TOP = "top"
    BOTTOM = "bottom"


#: A surface pixel: a face name plus checked coordinates ``0..=63``.
FacePos = namedtuple("FacePos", ["face", "x", "y"])


def to_world(pos: FacePos) -> tuple[float, float, float]:
    """The world-space ``(x, y, z)`` of the face pixel ``pos``."""
    return _native.topo_to_world(pos.face, pos.x, pos.y)


def to_strip(pos: FacePos) -> tuple[int, int]:
    """The ``(x, y)`` pixel of ``pos`` in the unwrapped 384×64 strip."""
    return _native.topo_to_strip(pos.face, pos.x, pos.y)


def step(pos: FacePos, direction: str) -> tuple[FacePos, str]:
    """Step one pixel in ``direction`` (``"up"|"down"|"left"|"right"``).

    Walking off an edge continues on the adjacent face with position **and**
    heading rotated. Returns ``(new_pos, new_direction)``.
    """
    face, x, y, new_dir = _native.topo_step(pos.face, pos.x, pos.y, direction)
    return FacePos(face, x, y), new_dir
