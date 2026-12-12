"""Assemble the single ``dy/dt = f(t, y)`` the solver integrates.

``tendency = reaction (v @ S.T, i.e. S @ v per depth column) + transport``.

Flatten convention: column state is ``(n_depths, n_state)``, flattened with
C-order ``ravel()`` and reshaped inside the RHS.

The kernel receives the spec's own state columns floored at ``eps_conc`` and
must return fluxes ``(n_depths, n_flux)`` with columns ordered by
``spec.flux_names`` (the stoichiometry is built in that order). Transport uses
the unfloored state.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from viva_reaction_transport import EPS_CONC
from viva_reaction_transport.forcing import ForcingInterpolator
from viva_reaction_transport.kernels import FluxKernel, get_kernel
from viva_reaction_transport.spec import ModelSpec
from viva_reaction_transport.transport import transport_tendency


def _params_at(spec: ModelSpec, t: float, param_drivers) -> dict:
    """Static params, with any driven parameter replaced by ``driver(t)``."""
    if not param_drivers:
        return spec.params
    params = dict(spec.params)
    for name, drv in param_drivers.items():
        params[name] = float(drv(t))
    return params


def assemble_reaction(y_col, t, spec: ModelSpec, forcing: ForcingInterpolator, *,
                      kernel: FluxKernel, env=None, param_drivers=None,
                      eps_conc: float = EPS_CONC) -> np.ndarray:
    """Reaction part ``v @ S.T``, shape ``(n_depths, n_state)``."""
    env = forcing.at(t) if env is None else env
    y_floored = np.maximum(y_col, eps_conc)
    v = kernel(y_floored, _params_at(spec, t, param_drivers), env, spec)
    return v @ spec.stoichiometry.T


def assemble_tendency(y_col, t, spec: ModelSpec, forcing: ForcingInterpolator, *,
                      kernel: FluxKernel, param_drivers=None,
                      eps_conc: float = EPS_CONC) -> np.ndarray:
    """Un-flattened ``(n_depths, n_state)`` tendency."""
    env = forcing.at(t)
    reaction = assemble_reaction(y_col, t, spec, forcing, kernel=kernel, env=env,
                                 param_drivers=param_drivers, eps_conc=eps_conc)
    return reaction + transport_tendency(y_col, spec.transport, env)


def make_rhs(spec: ModelSpec, forcing: ForcingInterpolator, *,
             kernel: FluxKernel | None = None,
             param_drivers: dict[str, Callable[[float], float]] | None = None,
             eps_conc: float = EPS_CONC) -> Callable[[float, np.ndarray], np.ndarray]:
    unknown = sorted(set(param_drivers or {}) - set(spec.params))
    if unknown:
        raise ValueError(f"param_drivers names unknown parameter(s) {unknown}; "
                         f"valid: {sorted(spec.params)}")
    kernel = kernel or get_kernel(spec.kernel_name)
    shape = (spec.n_depths, len(spec.state_names))

    def f(t: float, y_flat: np.ndarray) -> np.ndarray:
        y_col = np.asarray(y_flat, dtype=float).reshape(shape)
        return assemble_tendency(y_col, t, spec, forcing, kernel=kernel,
                                 param_drivers=param_drivers, eps_conc=eps_conc).ravel()

    return f
