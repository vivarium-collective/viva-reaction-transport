"""process-bigraph wrappers over the reaction-transport engine."""
from __future__ import annotations

import numpy as np
from engine_core import EngineProcess
from process_bigraph import Step

from viva_reaction_transport.forcing import ForcingInterpolator
from viva_reaction_transport.kernels import get_kernel
from viva_reaction_transport.simulator import simulate
from viva_reaction_transport.spec import build_spec, load_spec
from viva_reaction_transport.types import register_types

_SPEC_SCHEMA = {
    # exactly one of: spec_path (YAML file) or spec (raw dict)
    "spec_path": {"_type": "string", "_default": ""},
    "spec": {"_type": "tree", "_default": {}},
    # {delt, dzt, sources, mode, [temperature_read_ahead]}
    "forcing": {"_type": "tree", "_default": {}},
}


def _opt(config, key):
    """Optional config value; process-bigraph materialises unset nodes as ``{}``."""
    v = config.get(key)
    return None if v is None or (isinstance(v, dict) and not v) else v


def _load(config):
    if config.get("spec_path"):
        return load_spec(config["spec_path"])
    if config.get("spec"):
        return build_spec(config["spec"])
    raise ValueError("config needs 'spec_path' or 'spec'")


def _forcing(config, spec):
    f = dict(config.get("forcing") or {})
    sources = {k: np.asarray(v, dtype=float)
               for k, v in (f.get("sources") or spec.forcing.sources).items()}
    return ForcingInterpolator(
        sources, f.get("mode", spec.forcing.interpolation),
        delt=f["delt"], dzt=f["dzt"],
        temperature_read_ahead=f.get("temperature_read_ahead", 1.0))


class ReactionTransportUTCStep(Step):
    """One-shot uniform-time-course run: ``y0`` over ``t_span``, sampled at ``t_eval``."""

    config_schema = {
        **_SPEC_SCHEMA,
        "y0": {"_type": "node", "_default": None},
        "t_span": {"_type": "node", "_default": None},
        "t_eval": {"_type": "node", "_default": None},
        "rtol": {"_type": "node", "_default": None},
        "atol": {"_type": "node", "_default": None},
        "method": {"_type": "node", "_default": None},
    }

    def inputs(self):
        # optional initial-column override (coupling); falls back to config["y0"]
        return {"y0": "node"}

    def outputs(self):
        return {"trajectory": "node", "t": "node"}

    def update(self, state):
        c = self.config
        spec = _load(c)
        y0 = (state or {}).get("y0")
        if y0 is None or (isinstance(y0, dict) and not y0):
            y0 = c["y0"]
        res = simulate(spec, _forcing(c, spec), np.asarray(y0, dtype=float),
                       tuple(c["t_span"]), np.asarray(c["t_eval"], dtype=float),
                       rtol=_opt(c, "rtol"), atol=_opt(c, "atol"), method=_opt(c, "method"))
        return {"trajectory": res.state, "t": res.t}


class ReactionTransportProcess(EngineProcess):
    """Advances a column state by ``interval`` seconds per update.

    Ports come from ``config["inputs"]/["outputs"]``; ``state_port`` (default
    ``"state"``) names the input/output port carrying the ``(n_depths, n_state)`` array.
    Internal time ``t`` accumulates across calls so time-varying forcing stays aligned.
    """

    config_schema = {
        **EngineProcess.config_schema,
        **_SPEC_SCHEMA,
        "state_port": {"_type": "string", "_default": "state"},
        "t0": {"_type": "float", "_default": 0.0},
        "rtol": {"_type": "node", "_default": None},
        "atol": {"_type": "node", "_default": None},
        "method": {"_type": "node", "_default": None},
    }

    def build_engine(self, config):
        spec = _load(config)
        self._spec = spec
        self._kernel = get_kernel(spec.kernel_name)
        self._forcing = _forcing(config, spec)
        self._t = float(config.get("t0", 0.0))
        return spec

    def run(self, values, interval):
        port = self.config["state_port"]
        y0 = np.asarray(values[port], dtype=float)
        t0, t1 = self._t, self._t + float(interval)
        c = self.config
        res = simulate(self._spec, self._forcing, y0, (t0, t1), np.array([t1]),
                       kernel=self._kernel, rtol=_opt(c, "rtol"), atol=_opt(c, "atol"),
                       method=_opt(c, "method"))
        self._t = t1
        return {port: res.state[-1]}


def register(core):
    """Register the wrappers (and any custom types) into a process_bigraph core."""
    register_types(core)
    core.register_link("ReactionTransportUTCStep", ReactionTransportUTCStep)
    core.register_link("ReactionTransportProcess", ReactionTransportProcess)
    return core
