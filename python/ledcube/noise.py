"""Coherent 3D value noise (ledcube-py-spec §4.4) — ``ledcube.noise``.

Both functions are **vectorized**: pass an ``(N, 3)`` float32 ndarray of world
points and get an ``(N,)`` float32 array back in one FFI call (the loop runs in
Rust). A single ``(3,)`` point or ``(x, y, z)`` tuple returns a plain float.

Sampling at each pixel's world coordinate (``ledcube.topo.to_world``) is
seam-free across every cube edge, because the field is a pure function of the
continuous 3D position.
"""

from __future__ import annotations

from typing import Any

from . import _native


def value3(points: Any) -> Any:
    """Trilinear value noise in ``[0, 1]`` at each point."""
    return _native.noise_value3(points)


def fbm(points: Any, octaves: int = 4, lacunarity: float = 2.0, gain: float = 0.5) -> Any:
    """Fractional Brownian motion over :func:`value3`, output in ``[0, 1]``.

    ``octaves == 0`` returns ``0.0``; a single octave reduces to :func:`value3`.
    """
    return _native.noise_fbm(points, octaves, lacunarity, gain)
