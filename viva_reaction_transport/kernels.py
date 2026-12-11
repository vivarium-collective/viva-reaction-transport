"""Flux-kernel registry: the seam that keeps the engine model-agnostic.

A spec names a ``kernel:``; the engine resolves it with :func:`get_kernel`.
Model packages register their kernel with :func:`register_kernel`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:  # no runtime dependency (avoids import cycles)
    from .forcing import ColumnEnv
    from .spec import ModelSpec

FluxKernel = Callable[[np.ndarray, dict, "ColumnEnv", "ModelSpec"], np.ndarray]
"""``kernel(y, params, env, spec) -> v``.

Returns an array of shape ``(n_depths, n_flux)`` whose columns are ordered to
match ``spec.flux_names``: column ``j`` is the flux ``spec.flux_names[j]``. The
engine builds the stoichiometry matrix in that same order, so a kernel MUST
honor it.
"""

_REGISTRY: dict[str, FluxKernel] = {}


def register_kernel(name: str) -> Callable[[FluxKernel], FluxKernel]:
    """Decorator registering a kernel under ``name``; returns it unchanged."""

    def deco(fn: FluxKernel) -> FluxKernel:
        if name in _REGISTRY:
            raise ValueError(f"flux kernel {name!r} is already registered")
        _REGISTRY[name] = fn
        return fn

    return deco


def get_kernel(name: str) -> FluxKernel:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown flux kernel {name!r}; available: {sorted(_REGISTRY)}"
        ) from None
