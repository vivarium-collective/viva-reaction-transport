from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from viva_reaction_transport.forcing import ColumnEnv
from viva_reaction_transport.kernels import register_kernel
from viva_reaction_transport.rhs import assemble_reaction, assemble_tendency, make_rhs
from viva_reaction_transport.spec import load_spec

TOY = Path(__file__).parent / "fixtures" / "toy.yaml"


class _Forcing:
    def at(self, t):
        return ColumnEnv(temperature=np.zeros(1), par_surface=0.0, dzt=np.ones(1))


def test_toy_kernel_stoichiometric_signs():
    spec = load_spec(TOY)

    @register_kernel("toy")
    def toy(y, p, env, s):
        return np.full((y.shape[0], 1), 0.5)

    f = make_rhs(spec, _Forcing())
    dy = f(0.0, np.array([1.0, 2.0]))
    assert dy.shape == (2,)
    assert dy[0] == pytest.approx(-0.5) and dy[1] == pytest.approx(0.5)


def test_two_flux_name_binding():
    spec = load_spec(TOY)
    spec = replace(
        spec,
        flux_names=["r0", "r1"],
        # flux0: -A ... produces A ; flux1 produces B
        stoichiometry=np.array([[1.0, 0.0], [0.0, 1.0]]),
    )

    @register_kernel("toy")
    def toy(y, p, env, s):
        assert [*s.flux_names] == ["r0", "r1"]
        return np.tile([3.0, 7.0], (y.shape[0], 1))

    dy = make_rhs(spec, _Forcing())(0.0, np.array([1.0, 1.0]))
    assert dy[0] == pytest.approx(3.0)  # flux0 -> A
    assert dy[1] == pytest.approx(7.0)  # flux1 -> B


def test_kernel_receives_floored_state_and_driven_param():
    spec = load_spec(TOY)
    seen = {}

    def k(y, p, env, s):
        seen["y"], seen["k"] = y.copy(), p["k"]
        return np.zeros((y.shape[0], 1))

    y = np.array([[0.0, -1.0]])
    assemble_tendency(y, 5.0, spec, _Forcing(), kernel=k, param_drivers={"k": lambda t: 2 * t})
    assert (seen["y"] > 0).all() and seen["k"] == 10.0
    assemble_reaction(y, 0.0, spec, _Forcing(), kernel=k)
    assert seen["k"] == spec.params["k"]


def test_unknown_param_driver_raises():
    spec = load_spec(TOY)
    with pytest.raises(ValueError, match="nope"):
        make_rhs(spec, _Forcing(), kernel=lambda *a: None, param_drivers={"nope": lambda t: 1.0})
