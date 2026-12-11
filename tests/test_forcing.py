import numpy as np
import pytest

from viva_reaction_transport.forcing import ColumnEnv, ForcingInterpolator

DZT = np.array([1.0, 2.0])


def _sources(vals=(10.0, 20.0, 40.0)):
    a = np.array(vals)
    return {
        "Tdat": np.tile(a, (2, 1)),  # (n_depths, n_steps)
        "par_surf": a,
        "vert_diffusivity": np.tile(a, (2, 1)),
        "vert_velocity": np.tile(a, (2, 1)),
        "mld": a,
        "sal": np.tile(a, (2, 1)),
        "wind": a,
        "airpressure": a,
    }


def _fi(mode="linear", **kw):
    return ForcingInterpolator(_sources(), mode, delt=100.0, dzt=DZT, **kw)


def test_linear_half_index():
    # t=50 -> x=1.5 -> between 20 and 40 -> 30
    env = _fi(temperature_read_ahead=0.0).at(50.0)
    assert isinstance(env, ColumnEnv)
    assert env.par_surface == pytest.approx(30.0)
    assert env.temperature.tolist() == pytest.approx([30.0, 30.0])
    np.testing.assert_array_equal(env.dzt, DZT)


def test_step_mode_floors():
    env = _fi("step", temperature_read_ahead=0.0).at(50.0)  # x=1.5 -> idx 1
    assert env.par_surface == 20.0


def test_clamp_before_first_and_after_last():
    fi = _fi(temperature_read_ahead=0.0)
    assert fi.at(-1000.0).par_surface == 10.0
    assert fi.at(1e6).par_surface == 40.0


def test_temperature_read_ahead_shifts_temperature_only():
    # t=0 -> x=1; default read-ahead 1 -> temperature at x=2 (40), others at 1 (20)
    env = _fi().at(0.0)
    assert env.par_surface == 20.0
    assert env.temperature.tolist() == [40.0, 40.0]
    env0 = _fi(temperature_read_ahead=0.0).at(0.0)
    assert env0.temperature.tolist() == [20.0, 20.0]


def test_bad_mode_raises():
    with pytest.raises(ValueError):
        ForcingInterpolator(_sources(), "cubic", delt=1.0, dzt=DZT)
