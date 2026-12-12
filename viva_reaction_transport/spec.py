"""Model-spec schema, loader and validator for the data-defined reaction-transport ODE.

A spec is YAML holding a ``kernel`` name, state variables, named fluxes,
parameters, processes (each with ``consumes``/``produces`` maps of
state -> [flux names]), transport, forcing and solver blocks, and an optional
``coupling`` block. ``load_spec`` validates the raw dict (``validate_raw``),
raises ``SpecError`` on any problem, and assembles the stoichiometry matrix
``S`` with ``S[state, flux]``: ``+1`` for produces, ``-1`` for consumes. Flux
names are arbitrary strings (unique, and consistent with the processes); the
flux kernel is expected to return rates per second, so ``dy/dt = S @ v`` per column,
implemented row-wise as ``v @ S.T``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

REQUIRED_BLOCKS = ("kernel", "state_variables", "flux_names", "parameters", "processes",
                   "transport", "forcing", "solver")


class SpecError(ValueError):
    """Raised by ``load_spec`` when the spec fails validation."""


@dataclass
class TransportConfig:
    n_depths: int
    dzt: list[float]
    diffusivity: dict = field(default_factory=dict)
    advection: dict = field(default_factory=dict)
    sinking: dict = field(default_factory=dict)
    mixed_layer: dict = field(default_factory=dict)


@dataclass
class ForcingConfig:
    sources: dict
    interpolation: str = "linear"


@dataclass
class SolverConfig:
    engine: str
    method: str
    rtol: float
    atol: float
    output_cadence_s: float


@dataclass
class ModelSpec:
    kernel_name: str
    state_names: list[str]
    state_index: dict[str, int]
    params: dict[str, float]
    flux_names: list[str]
    stoichiometry: np.ndarray  # (n_state, n_flux), entries in {-1, 0, +1}
    transport: TransportConfig
    forcing: ForcingConfig
    solver: SolverConfig
    n_depths: int
    # parameters declared ``driver: external`` (drivable via make_rhs param_drivers)
    external_params: frozenset = frozenset()
    # optional raw ``coupling`` block (e.g. {"optical": {...}}); None if absent
    coupling: dict | None = None


def _param_value(v):
    """A parameter is a number, or ``{value: <num>, driver: external}``."""
    return v["value"] if isinstance(v, dict) else v


def _validate_coupling(coupling, states) -> list[str]:
    """Light validation of the optional ``coupling`` block (absent = valid)."""
    if coupling is None:
        return []
    if not isinstance(coupling, dict):
        return ["coupling must be a mapping"]
    opt = coupling.get("optical")
    if opt is None:
        return []
    if not isinstance(opt, dict):
        return ["coupling.optical must be a mapping"]
    errs: list[str] = []
    sh = opt.get("shading_states")
    if not isinstance(sh, list):
        errs.append("coupling.optical.shading_states must be a list of state names")
    else:
        for s in sh:
            if s not in states:
                errs.append(f"coupling.optical.shading_states unknown state variable {s!r}")
    if opt.get("direction") not in ("downward", "upward"):
        errs.append(
            f"coupling.optical.direction must be 'downward' or 'upward', "
            f"got {opt.get('direction')!r}")
    return errs


def validate_raw(raw) -> list[str]:
    """Return a list of error strings for a raw spec dict (empty = valid)."""
    errs: list[str] = []
    if not isinstance(raw, dict):
        return ["spec must be a mapping"]
    missing = [b for b in REQUIRED_BLOCKS if b not in raw]
    for b in missing:
        errs.append(f"missing required block: {b!r}")

    if "kernel" in raw and (not isinstance(raw["kernel"], str) or not raw["kernel"]):
        errs.append("kernel must be a non-empty string")

    states = raw.get("state_variables")
    if "state_variables" in raw and (not isinstance(states, dict) or not states):
        errs.append("state_variables must be a non-empty mapping")
        states = {}
    states = states or {}

    flux_names = raw.get("flux_names")
    if "flux_names" in raw and (not isinstance(flux_names, list) or not flux_names):
        errs.append("flux_names must be a non-empty list")
        flux_names = []
    flux_names = flux_names or []
    if len(set(flux_names)) != len(flux_names):
        errs.append("flux_names contains duplicates")
    for f in flux_names:
        if not isinstance(f, str):
            errs.append(f"flux name {f!r} must be a string")

    params = raw.get("parameters")
    if "parameters" in raw and not isinstance(params, dict):
        errs.append("parameters must be a mapping")
        params = {}
    params = params or {}
    for k, v in params.items():
        if isinstance(v, dict):
            if set(v) - {"value", "driver"} or "value" not in v:
                errs.append(f"parameter {k!r} mapping must have 'value' (+ optional 'driver')")
                continue
            if v.get("driver", "external") != "external":
                errs.append(f"parameter {k!r} driver must be 'external', got {v['driver']!r}")
            v = v["value"]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errs.append(f"parameter {k!r} must be numeric, got {v!r}")

    procs = raw.get("processes")
    if "processes" in raw and not isinstance(procs, dict):
        errs.append("processes must be a mapping")
        procs = {}
    for pname, p in (procs or {}).items():
        if not isinstance(p, dict):
            errs.append(f"process {pname!r} must be a mapping")
            continue
        if "law" not in p:
            errs.append(f"process {pname!r} missing 'law'")
        for prm in p.get("params", []) or []:
            if prm not in params:
                errs.append(f"process {pname!r} references unknown parameter {prm!r}")
        for key in ("consumes", "produces"):
            m = p.get(key) or {}
            if not isinstance(m, dict):
                errs.append(f"process {pname!r} {key} must map state -> [fluxes]")
                continue
            for s, fl in m.items():
                if s not in states:
                    errs.append(f"process {pname!r} {key} unknown state variable {s!r}")
                if not isinstance(fl, list):
                    errs.append(f"process {pname!r} {key}[{s!r}] must be a list of flux names")
                    continue
                if len(set(fl)) != len(fl):
                    errs.append(f"process {pname!r} {key}[{s!r}] lists a flux twice")
                for f in fl:
                    if f not in flux_names:
                        errs.append(
                            f"process {pname!r} {key}[{s!r}] unknown flux {f!r} "
                            f"(not in flux_names)")

    # a (state, flux) pair may appear only once across the whole spec, keeping S in {-1,0,1}
    seen: dict[tuple, str] = {}
    for pname, p in (procs or {}).items():
        if not isinstance(p, dict):
            continue
        for key in ("consumes", "produces"):
            m = p.get(key)
            if not isinstance(m, dict):
                continue
            for s, fl in m.items():
                if not isinstance(fl, list):
                    continue
                for f in fl:
                    if (s, f) in seen:
                        errs.append(
                            f"stoichiometry entry ({s!r}, {f!r}) defined by both "
                            f"{seen[(s, f)]!r} and {pname!r}")
                    seen[(s, f)] = pname

    tr = raw.get("transport")
    if "transport" in raw:
        if not isinstance(tr, dict) or not isinstance(tr.get("grid"), dict):
            errs.append("transport.grid block required")
        else:
            g = tr["grid"]
            n, dz = g.get("n_depths"), g.get("dzt")
            if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                errs.append("transport.grid.n_depths must be a positive integer")
            elif not isinstance(dz, list) or len(dz) != n:
                errs.append(
                    f"transport.grid.dzt length {len(dz) if isinstance(dz, list) else dz!r} "
                    f"!= n_depths {n}")
            for s in (tr.get("sinking") or {}):
                if s not in states:
                    errs.append(f"transport.sinking unknown state variable {s!r}")
    fo = raw.get("forcing")
    if "forcing" in raw and (not isinstance(fo, dict) or not isinstance(fo.get("sources"), dict)):
        errs.append("forcing.sources mapping required")
    errs.extend(_validate_coupling(raw.get("coupling"), states))
    so = raw.get("solver")
    if "solver" in raw:
        if not isinstance(so, dict):
            errs.append("solver must be a mapping")
        else:
            for k in ("engine", "method", "rtol", "atol", "output_cadence_s"):
                if k not in so:
                    errs.append(f"solver missing {k!r}")
    return errs


def _sinking_cfg(sk: dict, state_index: dict) -> dict:
    """``{var: m/day}`` -> transport form ``{velocity_m_per_day, state_indices}``.

    The transport operator applies one velocity to a set of state columns, so
    the spec's sinking variables must share a velocity.
    """
    if not sk or "state_indices" in sk:
        return sk
    unknown = [n for n in sk if n not in state_index]
    if unknown:
        raise SpecError(f"transport.sinking unknown state variable(s) {unknown!r}")
    vels = {float(v) for v in sk.values()}
    if len(vels) != 1:
        raise SpecError(f"transport.sinking needs a single common velocity, got {sorted(vels)}")
    return {"velocity_m_per_day": vels.pop(),
            "state_indices": sorted(state_index[n] for n in sk)}


def build_spec(raw: dict) -> ModelSpec:
    """Validate ``raw`` and assemble a ``ModelSpec`` (raises ``SpecError``)."""
    errs = validate_raw(raw)
    if errs:
        raise SpecError("invalid model spec:\n  - " + "\n  - ".join(errs))
    state_names = list(raw["state_variables"])
    state_index = {s: i for i, s in enumerate(state_names)}
    flux_names = list(raw["flux_names"])
    fidx = {f: j for j, f in enumerate(flux_names)}
    S = np.zeros((len(state_names), len(flux_names)))
    for p in raw["processes"].values():
        for key, sign in (("produces", 1.0), ("consumes", -1.0)):
            for s, fl in (p.get(key) or {}).items():
                for f in fl:
                    S[state_index[s], fidx[f]] = sign
    t = raw["transport"]
    transport = TransportConfig(
        n_depths=t["grid"]["n_depths"], dzt=[float(x) for x in t["grid"]["dzt"]],
        diffusivity=t.get("diffusivity") or {}, advection=t.get("advection") or {},
        sinking=_sinking_cfg(t.get("sinking") or {}, state_index), mixed_layer=t.get("mixed_layer") or {})
    f = raw["forcing"]
    forcing = ForcingConfig(sources=f["sources"], interpolation=f.get("interpolation", "linear"))
    s = raw["solver"]
    solver = SolverConfig(engine=s["engine"], method=s["method"], rtol=float(s["rtol"]),
                          atol=float(s["atol"]), output_cadence_s=float(s["output_cadence_s"]))
    return ModelSpec(
        kernel_name=raw["kernel"], state_names=state_names, state_index=state_index,
        params={k: float(_param_value(v)) for k, v in raw["parameters"].items()},
        flux_names=flux_names, stoichiometry=S, transport=transport,
        forcing=forcing, solver=solver, n_depths=transport.n_depths,
        external_params=frozenset(k for k, v in raw["parameters"].items()
                                  if isinstance(v, dict) and v.get("driver") == "external"),
        coupling=raw.get("coupling"))


def load_spec(path) -> ModelSpec:
    """Load and validate a YAML spec from ``path``."""
    path = Path(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return build_spec(raw)
