from pathlib import Path

import numpy as np
import pytest
from process_bigraph import allocate_core

from viva_reaction_transport.kernels import register_kernel
from viva_reaction_transport.process import (
    ReactionTransportProcess, ReactionTransportUTCStep, register)

TOY = str(Path(__file__).parent / "fixtures" / "toy.yaml")
_KEYS = ("Tdat", "par_surf", "vert_diffusivity", "vert_velocity", "mld", "sal",
         "wind", "airpressure")
FORCING = {"delt": 1.0, "dzt": [1.0], "mode": "linear",
           "sources": {k: ([[0.0] * 20] * 2 if k.startswith("vert") else [0.0] * 20)
                       for k in _KEYS}}


@pytest.fixture
def core():
    @register_kernel("toy")
    def toy(y, p, env, s):
        return p["k"] * y[:, :1]

    c = allocate_core()
    register(c)
    return c


def test_register_adds_links(core):
    assert "ReactionTransportUTCStep" in core.link_registry
    assert "ReactionTransportProcess" in core.link_registry


def test_utc_step_trajectory_shape(core):
    t_eval = [0.0, 1.0, 2.0, 4.0]
    step = ReactionTransportUTCStep(
        {"spec_path": TOY, "y0": [[1.0, 0.5]], "t_span": [0.0, 4.0],
         "t_eval": t_eval, "forcing": FORCING}, core=core)
    assert step.inputs() and step.outputs()
    out = step.update({})
    assert np.asarray(out["trajectory"]).shape == (4, 1, 2)
    assert len(out["t"]) == 4
    np.testing.assert_allclose(np.asarray(out["trajectory"]).sum(axis=2), 1.5, rtol=1e-6)


def test_process_advances_one_interval(core):
    proc = ReactionTransportProcess(
        {"spec_path": TOY, "forcing": FORCING,
         "inputs": {"state": "node"}, "outputs": {"state": "node"}}, core=core)
    assert proc.inputs() and proc.outputs()
    y0 = np.array([[1.0, 0.5]])
    out = proc.run({"state": y0}, 2.0)
    y1 = np.asarray(out["state"])
    assert y1.shape == (1, 2)
    np.testing.assert_allclose(y1.sum(), 1.5, rtol=1e-6)
    np.testing.assert_allclose(y1[0, 0], np.exp(-0.1 * 2.0), rtol=1e-3)
    # update() goes through the EngineProcess gather->run path
    out2 = proc.update({"state": y0}, 2.0)
    np.testing.assert_allclose(out2["state"], y1)
