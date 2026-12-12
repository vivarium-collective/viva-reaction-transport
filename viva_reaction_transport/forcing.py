"""Forcing as a function of continuous time ``t`` (seconds).

Forcing arrays are indexed by integer step. The engine evaluates time ``t`` at
the continuous index ``t/delt + 1`` (``+ temperature_read_ahead`` more for
temperature, matching models that read temperature one step ahead). ``step``
mode floors that index to a sample; ``linear`` interpolates between samples.
Out-of-range ``t`` clamps to the first/last sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MODES = ("linear", "step")


@dataclass
class ColumnEnv:
    """Per-column environment passed to flux kernels and transport."""
    dzt: np.ndarray                    # (n_depths,) layer thickness, m
    temperature: np.ndarray | None = None   # (n_depths,) deg C at the current time
    par_surface: float | None = None        # surface PAR at the current time
    vert_diffusivity: np.ndarray | None = None
    vert_velocity: np.ndarray | None = None
    mld: float | None = None
    salinity: np.ndarray | None = None
    wind: float | None = None
    airpressure: float | None = None


def _sample(arr, x: float, mode: str):
    """Sample ``arr`` along its last axis at continuous index ``x`` (clamped)."""
    arr = np.asarray(arr)
    last = arr.shape[-1] - 1
    x = min(max(x, 0.0), float(last))
    if mode == "step":
        return arr[..., int(np.floor(x + 1e-9))]
    i0 = int(np.floor(x))
    i1 = min(i0 + 1, last)
    w = x - i0
    if w == 0.0 or i0 == i1:
        return arr[..., i0]
    return (1.0 - w) * arr[..., i0] + w * arr[..., i1]


class ForcingInterpolator:
    def __init__(self, sources: dict, mode: str = "linear", *, delt: float,
                 dzt, temperature_read_ahead: float = 1.0):
        # ``temperature_read_ahead=1.0`` is a per-model convention (the vendored
        # BATS Tdat read-ahead); a model without one passes ``temperature_read_ahead=0``.
        # Source keys absent from ``sources`` yield ``None`` in the ColumnEnv.
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        self.mode = mode
        self.s = sources
        self.delt = float(delt)
        self.dzt = np.array(dzt, dtype=float)
        self.temperature_read_ahead = float(temperature_read_ahead)

    def at(self, t: float) -> ColumnEnv:
        s, m = self.s, self.mode
        x = t / self.delt + 1.0  # continuous eval index

        def g(key, xi=x):
            if key not in s:
                return None
            v = _sample(s[key], xi, m)
            return float(v) if np.ndim(v) == 0 else np.array(v, dtype=float)

        return ColumnEnv(
            temperature=g("Tdat", x + self.temperature_read_ahead),
            par_surface=g("par_surf"),
            dzt=self.dzt.copy(),
            vert_diffusivity=g("vert_diffusivity"),
            vert_velocity=g("vert_velocity"),
            mld=g("mld"),
            salinity=g("sal"),
            wind=g("wind"),
            airpressure=g("airpressure"),
        )
