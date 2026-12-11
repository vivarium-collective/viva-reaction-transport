"""Continuous transport operators for the data-defined BATS ODE.

Unlike the vendored model (Crank-Nicolson ``vertmix``, DST3 ``vertadv``,
``sink``, instantaneous ``redistribute_mixed_layer``), everything here is a
smooth-in-time per-second tendency ``dy/dt`` (units state/s) suitable for a
single ODE solve.  Layers are indexed top (0) to bottom (N-1); interface ``k``
is the top of layer ``k`` and interface ``N`` is the column bottom.
``vert_diffusivity`` and ``vert_velocity`` are interface arrays (N+1), as in
the vendored forcing; velocity is positive downward (m/s).

Operators
---------
* Diffusion: flux form ``F_k = -Kz_k (c_k - c_{k-1}) / (zmid_k - zmid_{k-1})``;
  closed (no-flux) at the surface and bottom, so it conserves mass exactly.
* Mixed layer: ``Kz`` at the interior interfaces of the ``ndml`` whole layers
  that fit within ``mld`` (vendored rule ``mld > zifc[iz+1]``) is raised to
  ``mixed_layer['kz_enhanced']`` (default 1.0 m^2/s). Matches the layer set of
  the vendored instantaneous homogenization (no ramp into the partial layer).
* Advection: advective form ``-w dc/dz`` with first-order upwind interface
  values (surface: c above = c_0; bottom: zero-gradient, mirroring the
  vendored bottom boundary condition).  A uniform profile has zero tendency.
* Sinking: TVD (van Leer MUSCL) upwind flux ``ws * c_face`` for variables in
  ``sinking['state_indices']`` at ``sinking['velocity_m_per_day']``; no flux
  through the surface, free export through the bottom interface.
"""
from __future__ import annotations

import numpy as np

from viva_reaction_transport.forcing import ColumnEnv
from viva_reaction_transport.spec import TransportConfig

SEC_PER_DAY = 86400.0
DEFAULT_KZ_ENHANCED = 1.0  # m^2/s; dz^2/K ~ minutes over a 30 m layer -> homogenizes


def _van_leer_slope(c: np.ndarray) -> np.ndarray:
    """Van Leer limited slope per layer (index space); 0 at the first/last layer
    (first-order there) and wherever the one-sided differences disagree in sign."""
    a = c[1:-1] - c[:-2]
    b = c[2:] - c[1:-1]
    ab = a * b
    den = a + b
    slope = np.zeros_like(c)
    ok = ab > 0
    slope[1:-1] = np.where(ok, 2.0 * ab / np.where(ok, den, 1.0), 0.0)
    return slope


def _interface_kz(tcfg: TransportConfig, env: ColumnEnv, dzt, zifc) -> np.ndarray:
    n = len(dzt)
    kz = np.zeros(n + 1) if env.vert_diffusivity is None else np.asarray(
        env.vert_diffusivity, float)[: n + 1].copy()
    mld = env.mld
    if mld is not None and mld > 0:
        kml = float(tcfg.mixed_layer.get("kz_enhanced", DEFAULT_KZ_ENHANCED))
        # Same layer set as the vendored redistribute_mixed_layer: whole layers
        # with ``mld > zifc[iz+1]`` (ndml of them). Enhanced Kz on the strictly
        # interior interfaces 1..ndml-1 only; no ramp into the first excluded layer.
        ndml = 0
        while ndml < n and mld > zifc[ndml + 1]:
            ndml += 1
        if ndml > 1:
            kz[1:ndml] = np.maximum(kz[1:ndml], kml)
    return kz


def transport_tendency(y_col: np.ndarray, tcfg: TransportConfig, env: ColumnEnv) -> np.ndarray:
    """Per-second transport tendency, shape ``(n_depths, n_state)``."""
    y = np.asarray(y_col, float)
    n = y.shape[0]
    dzt = np.asarray(env.dzt, float)
    zifc = np.concatenate([[0.0], np.cumsum(dzt)])
    zmid = zifc[:-1] + dzt / 2
    dz_mid = np.diff(zmid)  # distance between layer centres, length n-1
    tend = np.zeros_like(y)

    # --- diffusion (+ mixed layer as enhanced Kz), flux form, closed ends
    kz = _interface_kz(tcfg, env, dzt, zifc)
    flux = np.zeros((n + 1,) + y.shape[1:])  # downward flux at interfaces
    flux[1:n] = -kz[1:n, None] * (y[1:] - y[:-1]) / dz_mid[:, None]
    tend += (flux[:-1] - flux[1:]) / dzt[:, None]

    # --- advection (w positive downward), upwind, advective form
    if env.vert_velocity is not None:
        w = np.asarray(env.vert_velocity, float)[: n + 1].copy()
        w[0] = 0.0  # closed surface (assumption): no advective flux/convergence at the top
        above = np.vstack([y[:1], y])      # c above interface k (surface: c_0)
        below = np.vstack([y, y[-1:]])     # c below interface k (bottom: zero-gradient)
        c_if = np.where((w > 0)[:, None], above, below)
        fl = w[:, None] * c_if
        tend += (fl[:-1] - fl[1:]) / dzt[:, None] + y * ((w[1:] - w[:-1]) / dzt)[:, None]

    # --- sinking of flagged variables; open bottom
    sk = tcfg.sinking or {}
    idx = list(sk.get("state_indices", []))
    ws = float(sk.get("velocity_m_per_day", 0.0)) / SEC_PER_DAY
    if idx and ws != 0.0:
        c = y[:, idx]
        fs = np.zeros((n + 1, len(idx)))
        # interface k+1 is the bottom of layer k: MUSCL face value c_k + s_k/2 with a
        # van Leer (TVD) limited slope s_k; fs[0]=0 (no inflow at the surface), the
        # bottom interface exports the limited face value.
        fs[1:] = ws * (c + 0.5 * _van_leer_slope(c))
        tend[:, idx] += (fs[:-1] - fs[1:]) / dzt[:, None]
    return tend
