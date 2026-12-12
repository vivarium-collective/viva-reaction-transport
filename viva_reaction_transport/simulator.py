"""scipy ``solve_ivp`` wrapper for the data-defined reaction-transport ODE.

State layout: ``(n_depths, n_state)`` flattened C-order for the solver.
``Result.state`` is ``(len(t_eval), n_depths, n_state)``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix

from viva_reaction_transport.kernels import get_kernel
from viva_reaction_transport.rhs import assemble_reaction, make_rhs
from viva_reaction_transport.spec import ModelSpec

# scipy stiff integrators that accept a ``jac_sparsity`` pattern for the
# finite-difference Jacobian (LSODA/RK* do not).
_SPARSE_JAC_METHODS = frozenset({"BDF", "Radau"})


class SolverFailure(RuntimeError):
    """``solve_ivp`` did not return every requested output time."""


def jacobian_sparsity(spec: ModelSpec) -> csr_matrix:
    """Boolean ``(N, N)`` sparsity pattern of ``df/dy`` for the flattened state.

    State is flattened C-order as ``(n_depths, n_state)`` (index ``d*n_state + v``).
    The true Jacobian is block-banded:

    * **reaction** (``S @ v``) is local per depth -> a dense ``n_state x n_state``
      block on each depth's diagonal;
    * **diffusion / advection** couple a variable only to its value in the
      ADJACENT depths (same ``v``, depth ``d +- 1``);
    * **sinking** uses a van Leer (MUSCL) 2-cell upwind stencil, so a sinking
      variable also couples to depth ``d +- 2`` (same ``v``);
    * **optical coupling** (optional, from ``spec.coupling["optical"]``): light
      at a depth is attenuated cumulatively by the ``shading_states`` columns, so
      each shading column at depth ``d'`` couples to every state row at depth
      ``d >= d'`` (``direction: downward``, the default) or ``d <= d'``
      (``upward``). Absent ``coupling``/``optical`` -> no optical coupling.

    Returned pattern is a safe SUPERSET of the real structure (the reaction block
    is taken dense, and shading columns are coupled to every row in their direction),
    so the coloured finite-difference Jacobian is exact while using far fewer
    colours than ``N`` -> far fewer RHS evaluations per Jacobian.
    """
    nd = spec.n_depths
    ns = len(spec.state_names)
    N = nd * ns
    M = np.zeros((N, N), dtype=bool)
    arange = np.arange(ns)
    for d in range(nd):
        b = d * ns
        M[b:b + ns, b:b + ns] = True                 # reaction block (local, dense)
        for dd in (d - 1, d + 1):                     # diffusion / advection (same var)
            if 0 <= dd < nd:
                M[b + arange, dd * ns + arange] = True
    for v in (spec.transport.sinking or {}).get("state_indices", []):
        for d in range(nd):
            for dd in (d - 2, d + 2):                 # van Leer MUSCL 2-cell stencil
                if 0 <= dd < nd:
                    M[d * ns + v, dd * ns + v] = True
    opt = (spec.coupling or {}).get("optical")
    if opt:
        # Shading column at depth ``dp`` couples to all rows at depth ``dp`` and
        # deeper (downward) or shallower (upward); a superset of the real
        # light->growth->reaction dependency.
        direction = opt.get("direction", "downward")
        for v in (spec.state_index[n] for n in opt["shading_states"]):
            for dp in range(nd):
                col = dp * ns + v
                if direction == "downward":
                    M[dp * ns:, col] = True
                else:
                    M[:(dp + 1) * ns, col] = True
    return csr_matrix(M)


@dataclass
class Result:
    state: np.ndarray
    t: np.ndarray
    fluxes: np.ndarray | None = None
    solver_info: dict = field(default_factory=dict)


def simulate(spec: ModelSpec, forcing, y0, t_span, t_eval, *, kernel=None,
             rtol=None, atol=None, method=None, with_fluxes=False,
             param_drivers=None) -> Result:
    """Integrate the spec from ``y0`` ``(n_depths, n_state)`` over ``t_span`` (s).

    ``rtol``/``atol``/``method`` default to ``spec.solver``.
    """
    y0 = np.asarray(y0, dtype=float)
    t_eval = np.asarray(t_eval, dtype=float)
    shape = y0.shape
    s = spec.solver
    kernel = kernel or get_kernel(spec.kernel_name)
    f = make_rhs(spec, forcing, kernel=kernel, param_drivers=param_drivers)
    method_name = method or s.method
    # Stiff reaction-transport system: give the implicit solvers the known
    # block-banded Jacobian sparsity so the finite-difference Jacobian is built
    # with ~bandwidth colours instead of one RHS eval per state dimension.
    extra = {}
    if method_name in _SPARSE_JAC_METHODS:
        extra["jac_sparsity"] = jacobian_sparsity(spec)
    t0 = time.perf_counter()
    sol = solve_ivp(f, t_span, y0.ravel(), method=method_name,
                    t_eval=t_eval, rtol=s.rtol if rtol is None else rtol,
                    atol=s.atol if atol is None else atol, **extra)
    wall = time.perf_counter() - t0
    if sol.y.shape[1] != len(t_eval):
        raise SolverFailure(
            f"solve_ivp returned {sol.y.shape[1]} of {len(t_eval)} requested time points "
            f"(status {sol.status}: {sol.message})")
    state = sol.y.T.reshape((sol.y.shape[1],) + shape)
    fluxes = None
    if with_fluxes:
        fluxes = np.stack([assemble_reaction(state[i], sol.t[i], spec, forcing,
                                             kernel=kernel, param_drivers=param_drivers)
                           for i in range(len(sol.t))])
    info = dict(nfev=int(sol.nfev), njev=int(getattr(sol, "njev", 0)),
                success=bool(sol.success), status=int(sol.status),
                message=str(sol.message), wall_clock_s=wall)
    return Result(state=state, t=sol.t, fluxes=fluxes, solver_info=info)


def convergence_study(spec, forcing, y0, t_span, t_eval, golden_state,
                      *, kernel=None, tols=((1e-4, 1e-7), (1e-6, 1e-9), (1e-8, 1e-11)),
                      param_drivers=None):
    """Run at several (rtol, atol); return list of dicts with golden divergence.

    ``golden_state`` is ``(len(t_eval), n_depths, n_state)`` already restricted
    to the spec's columns. Divergence is the max over var/depth/time of
    ``|got-ref| / max(|ref|, EPS_CONC)`` and the max absolute error.
    """
    from viva_reaction_transport import EPS_CONC
    rows = []
    for rtol, atol in tols:
        r = simulate(spec, forcing, y0, t_span, t_eval, kernel=kernel, rtol=rtol, atol=atol,
                     param_drivers=param_drivers)
        ok = r.state.shape == golden_state.shape
        if ok:
            ae = np.abs(r.state - golden_state)
            rel = ae / np.maximum(np.abs(golden_state), EPS_CONC)
            mr, ma = float(np.nanmax(rel)), float(np.nanmax(ae))
        else:
            mr = ma = float("nan")
        rows.append(dict(rtol=rtol, atol=atol, max_rel=mr, max_abs=ma,
                         nfev=r.solver_info["nfev"], wall_clock_s=r.solver_info["wall_clock_s"],
                         success=r.solver_info["success"]))
    return rows


def self_convergence(spec, forcing, y0, t_span, t_eval, *,
                     kernel=None,
                     tols=((1e-3, 1e-6), (1e-4, 1e-7), (1e-5, 1e-8), (1e-6, 1e-9)),
                     with_euler=False, euler_dt=None, param_drivers=None):
    """Golden-independent convergence: do the ODE solutions converge to EACH OTHER?

    Runs ``simulate`` at each (rtol, atol) in ``tols`` (loosest -> tightest) and returns one row
    per successive pair with ``diff_scaled`` = max over var/depth/time of
    ``|y_k - y_{k+1}| / pool_peak`` (pool peak = max of the tightest solution over depth/time,
    floored at EPS_CONC) and ``diff_abs`` (max absolute). Cauchy behaviour = ``diff_scaled`` decreasing.

    With ``with_euler`` also integrates the SAME continuous RHS with fixed-step forward Euler
    (``euler_dt`` seconds, default the median spacing of ``t_eval``) and returns, under ``euler``,
    its scaled difference from the tightest adaptive solution next to the scaled difference of the
    second-tightest adaptive solution. Returns ``dict(rows=[...], euler=dict|None)``.
    """
    from viva_reaction_transport import EPS_CONC
    runs = [simulate(spec, forcing, y0, t_span, t_eval, kernel=kernel, rtol=r, atol=a,
                    param_drivers=param_drivers)
            for r, a in tols]
    best = runs[-1].state
    peak = np.maximum(np.abs(best).max(axis=(0, 1)), EPS_CONC)
    rows = []
    for k in range(len(runs) - 1):
        d = np.abs(runs[k].state - runs[k + 1].state)
        rows.append(dict(rtol=tols[k][0], next_rtol=tols[k + 1][0],
                         diff_scaled=float(np.nanmax(d / peak)), diff_abs=float(np.nanmax(d)),
                         nfev=runs[k].solver_info["nfev"],
                         wall_clock_s=runs[k].solver_info["wall_clock_s"]))
    euler = None
    if with_euler:
        t_eval = np.asarray(t_eval, dtype=float)
        dt = float(np.median(np.diff(t_eval))) if euler_dt is None else float(euler_dt)
        f = make_rhs(spec, forcing, kernel=kernel, param_drivers=param_drivers)
        shape = np.asarray(y0).shape
        y = np.asarray(y0, dtype=float).ravel().copy()
        t, out = float(t_span[0]), []
        for te in t_eval:
            while t < te - 1e-9:
                h = min(dt, te - t)
                y = y + h * f(t, y)
                t += h
            out.append(y.reshape(shape).copy())
        e = np.abs(np.stack(out) - best)
        a = np.abs(runs[-2].state - best)
        euler = dict(dt=dt, diff_scaled=float(np.nanmax(e / peak)),
                     adaptive_diff_scaled=float(np.nanmax(a / peak)))
    return dict(rows=rows, euler=euler)
