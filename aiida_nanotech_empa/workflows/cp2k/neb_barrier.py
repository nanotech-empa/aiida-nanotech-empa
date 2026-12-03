"""Check accepted CP2K BAND profiles against their replica SCF calculations."""

import math
import re

import numpy as np
from aiida import engine, orm
from ase.units import Hartree


def _scf_energies(text):
    """Read electronic status and full-precision energy for each force evaluation."""
    calls = []
    genuine_failure = False
    start = 0
    for energy in re.finditer(
        r"^\s*ENERGY\| Total FORCE_EVAL[^\n]*:\s*(\S+)", text, re.MULTILINE
    ):
        call = text[start : energy.start()]
        start = energy.end()
        timeout = "exceeded requested execution time" in call
        failed = "SCF run NOT converged" in call or "outer SCF loop FAILED" in call
        genuine_failure |= failed and not timeout
        ok = (
            "outer SCF loop converged" in call or "SCF run converged in" in call
        ) and not (failed or timeout)
        calls.append((float(energy[1]), ok))
    tail = text[start:]
    if (
        "SCF run NOT converged" in tail
        and "exceeded requested execution time" not in tail
    ):
        genuine_failure = True
    return calls, genuine_failure


def accepted_evaluations(main, calls):
    """Pair each reported band step with its own force evaluations, in order."""
    indices = [0] * len(calls)
    trial = {}
    accepted = []
    pattern = (
        r"NEB\| REPLICA Nr\.\s+(?P<replica>\d+)- Energy and Forces\s*"
        r"NEB\|\s*Total energy:\s*(?P<energy>\S+)"
        r"|STEP NUMBER\s*=\s*(?P<step>\d+)"
        r"|(?P<start>NEB\| Computing Energies and Forces)"
    )
    for match in re.finditer(pattern, main):
        if match["start"]:
            trial = {}
        elif match["step"] is not None:
            if int(match["step"]) != len(accepted):
                raise ValueError("Discontinuous steps in main BAND output")
            accepted.append([trial.get(i) for i in range(len(calls))])
        else:
            i = int(match["replica"]) - 1
            if not 0 <= i < len(calls):
                raise ValueError("Unexpected replica in force evaluation")
            index = indices[i]
            indices[i] += 1
            if index < len(calls[i]):
                energy, converged = calls[i][index]
                if converged and abs(float(match["energy"]) - energy) <= 1e-12:
                    trial[i] = energy
    return accepted


def barrier_window(rows, accepted, steps, ci_after, history, continuation):
    """Retain only consecutive, electronically verified profiles after CI activation."""
    window = list(history)
    saw_verified_profile = False
    previous_step = None
    for row in rows.splitlines():
        fields = row.split()
        if not fields or fields[0].startswith("#"):
            continue
        step = int(fields[0])
        if (previous_step is None and step != 0) or (
            previous_step is not None and step != previous_step + 1
        ):
            raise ValueError("Discontinuous BAND step numbers")
        previous_step = step
        if (
            step >= len(accepted)
            or len(fields) != 2 * len(accepted[step])
            or step >= len(steps)
            or steps[step] != step
        ):
            raise ValueError("Incomplete or inconsistent BAND energy record")
        energies = [float(v) for v in fields[1 : 1 + len(accepted[step])]]
        if not all(math.isfinite(v) for v in energies):
            raise ValueError("Non-finite replica energy")
        verified = all(
            energy is not None and abs(v - energy) <= 5.01e-10
            for v, energy in zip(energies, accepted[step])
        )
        saw_verified_profile |= verified
        if continuation and step == 0:
            continue  # The segment starts from the previous checkpoint.
        if step <= ci_after or not verified:
            window = []
            continue
        peak = max(energies)
        window.append([(peak - energies[0]) * Hartree, (peak - energies[-1]) * Hartree])
        window = window[-3:]
    if previous_step is None or len(steps) != previous_step + 1:
        raise ValueError("Missing accepted BAND energy record")
    if not saw_verified_profile:
        raise ValueError("No complete electronically verified BAND profile")
    return window, previous_step


def checkpoint_matches(repo, count, step):
    """Compare all saved restart positions with the last accepted XYZ frames (angstrom)."""
    restart = repo.get_object_content("aiida-1.restart")
    coords = re.findall(
        r"^\s*&REPLICA\s*$.*?^\s*&COORD\s*$(.*?)^\s*&END COORD\s*$",
        restart,
        re.MULTILINE | re.DOTALL,
    )
    files = {}
    for name in repo.list_object_names():
        match = re.fullmatch(r"aiida-pos-Replica_nr_(\d+)-1\.xyz", name)
        if match:
            files[int(match[1])] = name
    if len(coords) != count or set(files) != set(range(1, count + 1)):
        return False
    for i, block in enumerate(coords, 1):
        positions = [
            [float(v) for v in line.split()]
            for line in block.splitlines()
            if line.strip()
        ]
        lines = repo.get_object_content(files[i]).rstrip().splitlines()
        size = len(positions)
        if not size or len(lines) < size + 2 or lines[-size - 2].strip() != str(size):
            return False
        last = re.search(r"\bi\s*=\s*(\d+)\s*,", lines[-size - 1])
        if not last or int(last[1]) != step:
            return False
        xyz = [[float(v) for v in row.split()[1:4]] for row in lines[-size:]]
        if not np.allclose(positions, xyz, rtol=0, atol=1.0e-8):
            return False
    return True


@engine.calcfunction
def evaluate_barriers(
    retrieved, parameters, native_status, barrier_threshold_ev, previous=None
):
    """Return an auditable decision, linked to native outputs and the previous segment."""
    band = parameters["MOTION"]["BAND"]
    count = band["NUMBER_OF_REPLICA"]
    threshold = barrier_threshold_ev.value
    ci_after = (
        band.get("CI_NEB", {}).get("NSTEPS_IT", 5)
        if band["BAND_TYPE"] == "CI-NEB"
        else -1
    )
    old = previous.get_dict() if previous is not None else {}
    result = {
        "threshold_ev": threshold,
        "restarts_used": old.get("restarts_used", -1) + 1,
        "barrier_converged": False,
        "window_ev": [],
        "last_step": None,
        "ranges_ev": [],
        "usable_profiles": False,
        "reason": "incomplete_profiles",
    }
    repo = retrieved.base.repository
    try:
        replicas = []
        for index in range(1, count + 1):
            name = f"aiida-BAND{index:0{len(str(count))}d}.out"
            energies, failed = _scf_energies(repo.get_object_content(name))
            if failed:
                result["reason"] = "scf_failure"
                return orm.Dict(result)
            replicas.append(energies)
        accepted = accepted_evaluations(repo.get_object_content("aiida.out"), replicas)
        window, step = barrier_window(
            repo.get_object_content("aiida-1.ener"),
            accepted,
            native_status["accepted_band_steps"],
            ci_after,
            old.get("window_ev", []),
            previous is not None,
        )
        if not checkpoint_matches(repo, count, step):
            result["reason"] = "inconsistent_checkpoint"
            return orm.Dict(result)
    except (OSError, KeyError, ValueError) as exc:
        result["detail"] = str(exc)
        return orm.Dict(result)
    ranges = (
        [max(values) - min(values) for values in zip(*window)]
        if len(window) == 3
        else []
    )
    stable = bool(ranges) and max(ranges) <= threshold
    force_checks = {
        check["quantity"]
        for check in native_status.get_dict().get("last_band_convergence", [])
    }
    if stable and not {"RMS FORCE", "MAX FORCE"}.issubset(force_checks):
        result["reason"] = "missing_force_report"
        return orm.Dict(result)
    result.update(
        window_ev=window,
        last_step=step,
        ranges_ev=ranges,
        usable_profiles=True,
        barrier_converged=stable,
        reason="stable" if stable else "insufficient_stability",
    )
    return orm.Dict(result)
