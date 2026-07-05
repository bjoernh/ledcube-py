"""A dense per-pixel grid over all six faces (ledcube-py-spec §4.4) —
``ledcube.FaceGrid``.

The Python analogue of cubekit's ``topo::FaceGrid<T>``: one cell per surface
pixel (``6 · 64 · 64 = 24576``), keyed by ``(face, x, y)`` with the **same** flat
index ``face * 4096 + y * 64 + x`` (face-major, then row-major). Backed by a
``(6, 64, 64)`` numpy array so whole-grid work stays vectorized.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Face → canonical index (``front=0 … bottom=5``), matching cubekit's
#: ``Face::index``.
_FACE_INDEX = {
    "front": 0,
    "right": 1,
    "back": 2,
    "left": 3,
    "top": 4,
    "bottom": 5,
}

#: Cells per face and total surface cells (mirrors cubekit's ``FaceGrid``).
CELLS_PER_FACE = 64 * 64
CELLS = 6 * CELLS_PER_FACE


def _fi(face: Any) -> int:
    key = face if isinstance(face, str) else getattr(face, "value", face)
    try:
        return _FACE_INDEX[key]
    except KeyError:
        raise ValueError(f"unknown face {face!r}") from None


class FaceGrid:
    """A ``(6, 64, 64)`` grid of cells keyed by ``(face, x, y)``.

    ``data`` is the backing ``numpy`` array, indexed ``[face_index, y, x]`` for
    direct vectorized access; :meth:`get` / :meth:`set` take a face name (or a
    :class:`ledcube.Face`) and local ``x, y``.
    """

    def __init__(self, fill: Any = 0, dtype: Any = np.int32) -> None:
        self.data = np.full((6, 64, 64), fill, dtype=dtype)

    @staticmethod
    def idx(face: Any, x: int, y: int) -> int:
        """The flat index of ``(face, x, y)``: ``face * 4096 + y * 64 + x``."""
        return _fi(face) * CELLS_PER_FACE + y * 64 + x

    def get(self, face: Any, x: int, y: int) -> Any:
        """The cell at ``(face, x, y)``."""
        return self.data[_fi(face), y, x]

    def set(self, face: Any, x: int, y: int, value: Any) -> None:
        """Set the cell at ``(face, x, y)``."""
        self.data[_fi(face), y, x] = value

    def fill(self, value: Any) -> None:
        """Overwrite every cell with ``value``."""
        self.data[...] = value
