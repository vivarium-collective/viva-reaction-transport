from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from viva_reaction_transport.forcing import ColumnEnv
from viva_reaction_transport.kernels import register_kernel
from viva_reaction_transport.simulator import (
    SolverFailure, convergence_study, jacobian_sparsity, self_convergence, simulate)
from viva_reaction_transport.spec import load_spec

TOY = Path(__file__).parent / "fixtures" / "toy.yaml"


class _Forcing:
    def at(self, t):
        return ColumnEnv(temperature=np.zeros(1), par_surface=0.0, dzt=np.ones(1))


def _register_toy():
    @register_kernel("toy")
    def toy(y, p, env, s):
        return p["k"] * y[:, :1]          # flux = k*A ; A -> B


def test_integrate_toy_conserves_and_shapes():
    _register_toy()
    spec = load_spec(TOY)
    y0 = np.array([[1.0, 0.5]])
    t_eval = np.linspace(0.0, 4.0, 5)
    r = simulate(spec, _Forcing(), y0, (0.0, 4.0), t_eval, with_fluxes=True)
    assert r.state.shape == (5, spec.n_depths, len(spec.state_names))
    np.testing.assert_allclose(r.state.sum(axis=2), 1.5, rtol=1e-6)
    assert r.fluxes.shape == r.state.shape
    assert r.solver_info["success"]
    k = spec.params["k"]
    np.testing.assert_allclose(r.state[-1, 0, 0], np.exp(-k * 4.0), rtol=1e-3)


def test_solver_failure_on_missing_points(monkeypatch):
    _register_toy()
    spec = load_spec(TOY)
    from types import SimpleNamespace
    from viva_reaction_transport import simulator as sim

    def short(*a, **k):
        return SimpleNamespace(y=np.zeros((2, 1)), t=np.zeros(1), nfev=1, njev=0,
                               success=False, status=-1, message="stalled")

    monkeypatch.setattr(sim, "solve_ivp", short)
    with pytest.raises(SolverFailure, match="stalled"):
        simulate(spec, _Forcing(), np.array([[1.0, 0.5]]), (0.0, 1.0),
                 np.array([0.0, 1.0]))


def test_convergence_harnesses():
    _register_toy()
    spec = load_spec(TOY)
    y0 = np.array([[1.0, 0.5]])
    t_eval = np.linspace(0.0, 2.0, 3)
    gold = simulate(spec, _Forcing(), y0, (0.0, 2.0), t_eval, rtol=1e-10, atol=1e-12).state
    rows = convergence_study(spec, _Forcing(), y0, (0.0, 2.0), t_eval, gold)
    assert len(rows) == 3 and rows[-1]["max_rel"] < 1e-5
    sc = self_convergence(spec, _Forcing(), y0, (0.0, 2.0), t_eval, with_euler=True)
    assert len(sc["rows"]) == 3 and sc["euler"] is not None


def _big_spec(coupling, nd=4):
    spec = load_spec(TOY)
    names = ["A", "B", "C"]
    tr = replace(spec.transport, n_depths=nd, dzt=[1.0] * nd,
                 sinking={"velocity_m_per_day": 1.0, "state_indices": [0]})
    return replace(spec, state_names=names, state_index={n: i for i, n in enumerate(names)},
                   n_depths=nd, transport=tr, coupling=coupling)


def _reference(spec, direction):
    nd, ns = spec.n_depths, len(spec.state_names)
    ref = np.zeros((nd * ns, nd * ns), dtype=bool)
    for d in range(nd):
        for v1 in range(ns):
            for v2 in range(ns):
                ref[d * ns + v1, d * ns + v2] = True            # reaction block
    for d in range(nd):
        for v in range(ns):
            for dd in (d - 1, d + 1):                           # diffusion/advection
                if 0 <= dd < nd:
                    ref[d * ns + v, dd * ns + v] = True
    for d in range(nd):
        for dd in (d - 2, d + 2):                               # sinking (state 0)
            if 0 <= dd < nd:
                ref[d * ns + 0, dd * ns + 0] = True
    opt = (spec.coupling or {}).get("optical")
    sh = [spec.state_index[n] for n in opt["shading_states"]] if opt else []
    for v in sh:
        for dp in range(nd):                                    # optical coupling
            for d in range(nd):
                if (direction == "downward" and d >= dp) or (direction == "upward" and d <= dp):
                    for r in range(ns):
                        ref[d * ns + r, dp * ns + v] = True
    return ref


@pytest.mark.parametrize("direction", ["downward", "upward"])
def test_jacobian_sparsity_superset_of_reference(direction):
    cpl = {"optical": {"shading_states": ["B", "C"], "direction": direction}}
    spec = _big_spec(cpl)
    pat = jacobian_sparsity(spec).toarray()
    ref = _reference(spec, direction)
    assert pat.shape == ref.shape
    assert pat[ref].all()                 # real subset of derived
    assert (pat == ref).all()             # and derived is exactly the declared structure
    # optical entry genuinely present: deepest row <- shallowest shading column (downward)
    ns = 3
    if direction == "downward":
        assert pat[3 * ns + 0, 0 * ns + 1]
        assert not pat[0 * ns + 0, 3 * ns + 1]
    else:
        assert pat[0 * ns + 0, 3 * ns + 1]
        assert not pat[3 * ns + 0, 0 * ns + 1]


def test_no_optical_coupling_when_absent():
    for cpl in (None, {}, {"other": 1}):
        spec = _big_spec(cpl)
        pat = jacobian_sparsity(spec).toarray()
        ref = _reference(spec, "downward")        # no shading states -> stencils only
        assert (pat == ref).all()
        assert not pat[3 * 3 + 0, 0 * 3 + 1]      # no long-range optical entry
        assert not pat[0, 3 * 3 + 0]
        assert pat[1 * 3 + 0, 3 * 3 + 0]          # sinking +-2 stencil intact


def test_param_drivers_threaded_through_entry_points():
    _register_toy()
    spec = load_spec(TOY)
    y0 = np.array([[1.0, 0.5]])
    t_eval = np.linspace(0.0, 4.0, 5)
    r = simulate(spec, _Forcing(), y0, (0.0, 4.0), t_eval,
                 param_drivers={"k": lambda t: 0.5}, with_fluxes=True)
    np.testing.assert_allclose(r.state[-1, 0, 0], np.exp(-0.5 * 4.0), rtol=1e-3)
    assert r.state[-1, 0, 0] < np.exp(-spec.params["k"] * 4.0)
    rows = convergence_study(spec, _Forcing(), y0, (0.0, 4.0), t_eval, r.state,
                             param_drivers={"k": lambda t: 0.5})
    assert rows[-1]["max_abs"] < 1e-4
    sc = self_convergence(spec, _Forcing(), y0, (0.0, 4.0), t_eval,
                          param_drivers={"k": lambda t: 0.5})
    assert len(sc["rows"]) == 3
