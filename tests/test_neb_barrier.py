from types import SimpleNamespace

import pytest
from aiida import orm
from aiida.common import AttributeDict

from aiida_nanotech_empa.workflows.cp2k import neb_workchain
from aiida_nanotech_empa.workflows.cp2k.neb_barrier import _scf_energies, barrier_window


def test_bidirectional_window_and_checkpoint():
    rows = "0 -10 -9 -10 1 1\n1 -10 -9 -10 1 1\n2 -10 -9 -9.5 1 1"
    allowed = [[-10, -9, -10], [-10, -9, -10], [-10, -9, -9.5]]
    window, step = barrier_window(rows, allowed, [0, 1, 2], 1, [], False)
    assert len(window) == 1 and step == 2
    result, _ = barrier_window(rows, allowed, [0, 1, 2], 0, window, True)
    assert len(result) == 3
    assert (
        len({r[0] for r in result}) == 1
        and max(r[1] for r in result) - min(r[1] for r in result) > 10
    )
    with pytest.raises(ValueError, match="electronically verified"):
        barrier_window(rows, [[None, -9, -10]] * 3, [0, 1, 2], 0, window, True)
    with pytest.raises(ValueError):
        barrier_window(rows, allowed, [0, 1], 0, [], False)


def test_final_timed_out_trial_and_real_scf_failure():
    good = "outer SCF loop converged\n ENERGY| Total FORCE_EVAL energy [a.u.]: -1.2\n"
    bad = "SCF run NOT converged\n ENERGY| Total FORCE_EVAL energy [a.u.]: -1.1\n"
    assert _scf_energies(good + "exceeded requested execution time\n" + bad) == (
        [(-1.2, True), (-1.1, False)],
        False,
    )
    assert _scf_energies(good + bad) == ([(-1.2, True), (-1.1, False)], True)


@pytest.mark.parametrize("stable, expected", [(True, True), (False, False)])
def test_exact_budget_on_two_walltimes(
    aiida_profile_clean, monkeypatch, stable, expected
):
    assert aiida_profile_clean.is_test_profile
    files = [
        {"name": name, "isdir": False, "attributes": SimpleNamespace(st_size=2)}
        for name in [
            "aiida-1.restart",
            "aiida-BAND1-RESTART.wfn",
            "aiida-BAND2-RESTART.wfn",
            "aiida-BAND3-RESTART.wfn",
        ]
    ]

    def mapping(**kwargs):
        return AttributeDict(kwargs)

    child = SimpleNamespace(
        is_finished_ok=False,
        exit_status=400,
        inputs=mapping(parameters={}),
        outputs=mapping(
            output_parameters={"termination_reason": "walltime"},
            retrieved=object(),
            remote_folder=SimpleNamespace(listdir_withattributes=lambda: files),
            **{f"opt_replica_{i:03d}": object() for i in range(3)},
        ),
    )
    ctx = mapping(
        neb=child,
        neb_params={"number_of_replica": 3},
        restarts_used=0,
        remaining_it_steps=3,
    )
    cls = neb_workchain.Cp2kNebWorkChain
    chain = SimpleNamespace(
        ctx=ctx,
        inputs=mapping(
            max_automatic_restarts=orm.Int(1), barrier_threshold_ev=orm.Float(0.05)
        ),
        report=lambda m: None,
    )
    chain._wavefunctions = lambda: cls._wavefunctions(chain)
    decisions = []

    def evaluate(*args, previous=None):
        decisions.append(previous)
        return {
            "usable_profiles": True,
            "barrier_converged": bool(previous) and stable,
            "last_step": 2,
        }

    monkeypatch.setattr(neb_workchain, "evaluate_barriers", evaluate)
    cls.inspect_segment(chain)
    assert ctx.needs_segment and ctx.restarts_used == 1 and ctx.remaining_it_steps == 1
    cls.inspect_segment(chain)
    assert (
        not ctx.needs_segment
        and ctx.restarts_used == 1
        and ctx.barrier_result["barrier_converged"] is expected
    )
    assert decisions[0] is None and len(decisions) == 2


def test_same_energy_after_timeout_does_not_erase_accepted_step():
    from aiida_nanotech_empa.workflows.cp2k.neb_barrier import accepted_evaluations

    evaluation = "NEB| Computing Energies and Forces\nNEB| REPLICA Nr.    1- Energy and Forces\nNEB| Total energy: -1.000000000000\n"
    main = (
        evaluation + "STEP NUMBER = 0\n" + evaluation + "STEP NUMBER = 1\n" + evaluation
    )
    calls = [[(-1.0, True), (-1.0, True), (-1.0, False)]]
    assert accepted_evaluations(main, calls) == [[-1.0], [-1.0]]
    assert accepted_evaluations(main + "STEP NUMBER = 2\n", calls)[-1] == [None]


def test_evaluate_barriers_on_native_file_formats(aiida_profile_clean):
    from io import StringIO

    from aiida_nanotech_empa.workflows.cp2k.neb_barrier import evaluate_barriers

    repo = orm.FolderData()
    positions = ["1.0 0.0 0.0", "2.0 0.0 0.0", "3.0 0.0 0.0"]
    data = {
        "aiida-1.restart": "".join(
            f" &REPLICA\n &COORD\n {xyz}\n &END COORD\n &END REPLICA\n"
            for xyz in positions
        )
    }
    energies = [-11.0, -10.5, -10.99]
    main = []
    records = []
    for step in range(4):
        main.append("NEB| Computing Energies and Forces\n")
        for i, e in enumerate(energies, 1):
            main.append(
                f" NEB| REPLICA Nr. {i}- Energy and Forces\n NEB| Total energy: {e:.12f}\n"
            )
            name = f"aiida-BAND{i}.out"
            data[name] = (
                data.get(name, "")
                + f"outer SCF loop converged\n ENERGY| Total FORCE_EVAL energy [a.u.]: {e:.15f}\n"
            )
            trajectory = f"aiida-pos-Replica_nr_{i}-1.xyz"
            data[trajectory] = (
                data.get(trajectory, "")
                + f"1\n i = {step}, E = {e}\n H {positions[i - 1]}\n"
            )
        main.append(f" STEP NUMBER = {step}\n")
        records.append(f"{step} -11.000000000 -10.500000000 -10.990000000 1.0 1.0\n")
    data["aiida.out"] = "".join(main)
    data["aiida-1.ener"] = "".join(records)
    # One more timed-out trial with identical energy on the fixed endpoint.
    data["aiida-BAND1.out"] += (
        "SCF run terminated - exceeded requested execution time\nSCF run NOT converged\n ENERGY| Total FORCE_EVAL energy [a.u.]: -11.000000000000000\n"
    )
    for k, t in data.items():
        repo.base.repository.put_object_from_filelike(StringIO(t), k)
    inputs = {
        "parameters": orm.Dict(
            {
                "MOTION": {
                    "BAND": {
                        "NUMBER_OF_REPLICA": 3,
                        "BAND_TYPE": "CI-NEB",
                        "CI_NEB": {"NSTEPS_IT": 0},
                    }
                }
            }
        ),
        "native_status": orm.Dict(
            {
                "accepted_band_steps": [0, 1, 2, 3],
                "last_band_convergence": [
                    {"quantity": "RMS FORCE"},
                    {"quantity": "MAX FORCE"},
                ],
            }
        ),
        "barrier_threshold_ev": orm.Float(0.05),
    }
    output = evaluate_barriers(repo, **inputs)
    assert output["barrier_converged"] and output["ranges_ev"] == [0.0, 0.0]
    assert output.creator.inputs.retrieved.uuid == repo.uuid
    damaged = repo.clone()
    damaged.base.repository.put_object_from_filelike(
        StringIO(data["aiida-1.restart"].replace("2.0 0.0 0.0", "2.5 0.0 0.0")),
        "aiida-1.restart",
    )
    assert evaluate_barriers(damaged, **inputs)["reason"] == "inconsistent_checkpoint"


@pytest.mark.parametrize(
    "budget,threshold,valid",
    [
        (0, None, True),
        (1, 0.05, True),
        (-1, 0.05, False),
        (1, None, False),
        (1, 0.0, False),
        (1, -0.1, False),
    ],
)
def test_opt_in_policy_inputs(aiida_profile_clean, budget, threshold, valid):
    values = {"max_automatic_restarts": orm.Int(budget)}
    if threshold is not None:
        values["barrier_threshold_ev"] = orm.Float(threshold)
    assert (neb_workchain._validate_inputs(values) is None) is valid
