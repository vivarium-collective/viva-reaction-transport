import numpy as np

from viva_reaction_transport.forcing import ColumnEnv
from viva_reaction_transport.spec import TransportConfig
from viva_reaction_transport.transport import transport_tendency

DZT = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
N = len(DZT)


def _tcfg(**kw):
    return TransportConfig(n_depths=N, dzt=list(DZT), **kw)


def _env(**kw):
    return ColumnEnv(temperature=np.full(N, 10.0), par_surface=0.0, dzt=DZT, **kw)


def test_closed_diffusion_conserves_mass():
    rng = np.random.default_rng(0)
    y = rng.uniform(0.1, 5.0, size=(N, 3))
    env = _env(vert_diffusivity=np.array([0.0, 1e-3, 5e-3, 2e-3, 1e-3, 0.0]))
    tend = transport_tendency(y, _tcfg(), env)
    assert np.abs(tend).max() > 0
    net = (tend * DZT[:, None]).sum(axis=0)
    print("diffusion net mass tendency:", net)
    assert np.allclose(net, 0.0, atol=1e-12)
    # one explicit step conserves total mass
    dt = 10.0
    y2 = y + dt * tend
    assert np.allclose((y2 * DZT[:, None]).sum(0), (y * DZT[:, None]).sum(0), rtol=0, atol=1e-12)


def test_mixed_layer_diffusion_conserves_mass():
    y = np.linspace(1, 9, N)[:, None] ** 2
    env = _env(vert_diffusivity=np.full(N + 1, 1e-4), mld=65.0)
    tend = transport_tendency(y, _tcfg(), env)
    assert abs((tend * DZT[:, None]).sum()) < 1e-12


def test_uniform_profile_zero_advective_tendency():
    y = np.full((N, 2), 3.7)
    env = _env(vert_velocity=np.array([0.0, 1e-5, 2e-5, 2e-5, 1e-5, 0.0]))
    tend = transport_tendency(y, _tcfg(), env)
    # advective form -w dc/dz: uniform c, w converges -> flux form would be nonzero,
    # the advective form used here must vanish up to the dw/dz term handled in-source
    assert tend.shape == y.shape
    uniform_w = _env(vert_velocity=np.full(N + 1, 1e-5))
    t2 = transport_tendency(y, _tcfg(), uniform_w)
    assert np.allclose(t2, 0.0, atol=1e-15)


def test_sinking_exports_only_through_bottom():
    y = np.zeros((N, 2))
    y[:, 1] = np.array([4.0, 3.0, 2.0, 1.5, 1.0])
    y[:, 0] = 1.0
    cfg = _tcfg(sinking={"state_indices": [1], "velocity_m_per_day": 8.64})
    tend = transport_tendency(y, cfg, _env())
    assert np.all(tend[:, 0] == 0.0)  # unflagged untouched
    ws = 8.64 / 86400.0
    # surface: no inflow, so top layer can only lose
    assert tend[0, 1] < 0
    # column mass change = -(bottom export flux)
    dm = (tend[:, 1] * DZT).sum()
    c = y[:, [1]]
    from viva_reaction_transport.transport import _van_leer_slope
    bottom = ws * (c[-1, 0] + 0.5 * _van_leer_slope(c)[-1, 0])
    print("sinking dM/dt", dm, "bottom export", -bottom)
    assert np.isclose(dm, -bottom, rtol=0, atol=1e-15)
    assert dm < 0
