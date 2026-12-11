import copy
from pathlib import Path

import pytest
import yaml

from viva_reaction_transport.spec import SpecError, build_spec, load_spec, validate_raw

TOY = Path(__file__).parent / "fixtures" / "toy.yaml"


def _raw():
    return yaml.safe_load(TOY.read_text())


def test_assembles_stoichiometry():
    s = load_spec(TOY)
    assert s.kernel_name == "toy"
    assert s.state_index == {"A": 0, "B": 1}
    assert s.stoichiometry.tolist() == [[-1.0], [1.0]]
    assert s.coupling is None


def test_unknown_flux_in_process_is_rejected():
    raw = _raw()
    raw["processes"]["rxn"]["produces"]["B"] = ["ghost"]
    assert any("ghost" in e for e in validate_raw(raw))


def test_arbitrary_flux_names_accepted():
    raw = _raw()
    raw["flux_names"] = ["anything_goes"]
    raw["processes"]["rxn"]["consumes"] = {"A": ["anything_goes"]}
    raw["processes"]["rxn"]["produces"] = {"B": ["anything_goes"]}
    assert validate_raw(raw) == []


def test_duplicate_flux_names_rejected():
    raw = _raw()
    raw["flux_names"] = ["r", "r"]
    assert any("duplicates" in e for e in validate_raw(raw))


def test_missing_kernel_field_is_rejected():
    raw = _raw()
    del raw["kernel"]
    with pytest.raises(SpecError):
        build_spec(raw)


def test_duplicate_state_flux_pair_is_rejected():
    raw = _raw()
    raw["processes"]["rxn2"] = {"law": "x", "consumes": {"A": ["r"]}}
    assert any("defined by both" in e for e in validate_raw(raw))


def test_coupling_optical_happy_path():
    raw = _raw()
    raw["coupling"] = {"optical": {"shading_states": ["A", "B"], "direction": "downward"}}
    s = build_spec(raw)
    assert s.coupling == raw["coupling"]


def test_coupling_unknown_shading_state_rejected():
    raw = copy.deepcopy(_raw())
    raw["coupling"] = {"optical": {"shading_states": ["A", "nope"], "direction": "upward"}}
    assert any("nope" in e for e in validate_raw(raw))


def test_coupling_bad_direction_rejected():
    raw = _raw()
    raw["coupling"] = {"optical": {"shading_states": ["A"], "direction": "sideways"}}
    assert any("direction" in e for e in validate_raw(raw))
