"""Check real process admission and one-based diagnostics without native jobs."""

import pytest
import test_fragment_serial
from aiida import engine, orm
from test_fragment_serial import TestWorkflow, run_case

from aiida_nanotech_empa.utils.fragment_partition import adsorption_fragment_charges
from aiida_nanotech_empa.workflows.cp2k.fragment_separation import (
    Cp2kFragmentSeparationWorkChain,
)

pytest_plugins = ["aiida.tools.pytest_fixtures"]
source_inputs = test_fragment_serial.source_inputs


@pytest.mark.parametrize(
    ("second", "charge", "error"),
    [
        ([0, 1, 4, 5], 0, "Atom 1 belongs to both 'water_a' and 'water_b'"),
        ([1, 4], 0, "missing from the physical fragments: 6"),
        ([1, 4, 5], 1, "charges sum to +1; the full-system charge is 0"),
    ],
)
def test_invalid_input_creates_no_process(source_inputs, second, charge, error):
    inputs = dict(source_inputs)
    inputs["fragments"] = {
        "all": orm.List(list(range(6))),
        "water_a": orm.List([0, 2, 3]),
        "water_b": orm.List(second),
    }
    inputs["dft_params"] = orm.Dict({"charges": {"all": 0, "water_b": charge}})
    before = orm.QueryBuilder().append(orm.ProcessNode).count()
    with pytest.raises(ValueError) as caught:
        engine.run_get_node(Cp2kFragmentSeparationWorkChain, **inputs)
    assert error in str(caught.value)
    assert orm.QueryBuilder().append(orm.ProcessNode).count() == before


@pytest.mark.parametrize(
    ("fragments", "error"),
    [
        ({"all": [0, 1]}, "Add the physical fragments"),
        (
            {"all": [0], "a": [0], "b": [1]},
            "Full system 'all' is missing atom indices: 2",
        ),
        ({"a": [], "b": [0, 1]}, "has no atoms"),
        ({"a": [0, 0], "b": [1]}, "Repeated atom indices in fragment 'a': 1"),
        ({"a": [-1], "b": [1]}, "outside 1..2: 0"),
        ({"a": [0], "b": [2]}, "outside 1..2: 3"),
        ({"a": [False], "b": [1]}, "non-integer"),
    ],
)
def test_malformed_partitions(fragments, error):
    with pytest.raises(ValueError) as caught:
        adsorption_fragment_charges(2, fragments, {})
    assert error in str(caught.value)


def test_multi_component_partition_ionic_fragments_and_reference():
    fragments = {"first": [1], "second": [2], "third": [0]}
    charges = {"first": 1, "second": -1}
    assert adsorption_fragment_charges(3, fragments, charges) == {
        **charges,
        "third": 0,
        "all": 0,
    }
    assert (
        adsorption_fragment_charges(3, {"all": [2, 0, 1], **fragments}, charges)["all"]
        == 0
    )


def test_unknown_fragment_charge_is_reported(source_inputs):
    inputs = dict(source_inputs)
    inputs["dft_params"] = orm.Dict({"charges": {"water_typo": 1}})
    assert (
        Cp2kFragmentSeparationWorkChain.validate_inputs(inputs)
        == "Charges specified for unknown fragments: water_typo."
    )


class LegacyScfContext(TestWorkflow):
    """Exercise stage re-entry with a pre-validation context shape."""

    def run_scfs(self):
        self.ctx.pop("charges", None)
        return super().run_scfs()


def test_legacy_context_and_implicit_full_charge_reach_native_builder(source_inputs):
    inputs = dict(source_inputs)
    inputs["fragments"] = {k: v for k, v in inputs["fragments"].items() if k != "all"}
    inputs["dft_params"] = orm.Dict({"charges": {"water_a": 1}})
    _, node, _, payloads, _ = run_case(inputs, True, cls=LegacyScfContext)
    assert node.is_finished_ok
    assert {
        row["name"]: row["parameters"]["FORCE_EVAL"]["DFT"]["CHARGE"]
        for row in payloads[:-1]
    } == {
        "scf.all": 1,
        "scf.water_a": 1,
        "scf.water_b": 0,
        "opt.water_a": 1,
        "opt.water_b": 0,
    }


def test_auxiliary_charge_cannot_override_the_partition(source_inputs):
    inputs = dict(source_inputs)
    inputs["auxilary_dictionaries"] = {
        "override": orm.Dict({"FORCE_EVAL": {"DFT": {"CHARGE": 1}}})
    }
    assert "Auxiliary DFT/CHARGE" in Cp2kFragmentSeparationWorkChain.validate_inputs(
        inputs
    )
