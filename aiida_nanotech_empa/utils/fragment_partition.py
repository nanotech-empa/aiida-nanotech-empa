"""Adsorption partitions use zero-based inputs and one-based diagnostic messages."""

from collections import Counter
from math import isclose, isfinite
from numbers import Integral


def _atom_numbers(indices):
    return ", ".join(str(index + 1) for index in sorted(indices))


def adsorption_fragment_charges(atom_count, fragments, charges):
    """Validate the partition and return the charges for the physical and full SCFs.

    The optional `all` row describes the reference system. Its atoms are
    excluded from the partition count and its charge defaults to the sum.
    Invalid form data raises ValueError for display in the adsorption editor.
    """
    expected = set(range(atom_count))
    owners = {}
    component_charges = {}
    if not isinstance(charges, dict):
        raise ValueError(  # noqa: TRY004
            "Fragment charges must be a mapping from fragment names to charges."
        )
    unknown = charges.keys() - (set(fragments) | {"all"})
    if unknown:
        raise ValueError(
            "Charges specified for unknown fragments: "
            + ", ".join(sorted(unknown))
            + "."
        )
    for name, sites in fragments.items():
        counts = Counter()
        for site in sites:
            if isinstance(site, bool) or not isinstance(site, Integral):
                raise ValueError(  # noqa: TRY004
                    f"Fragment '{name}' contains a non-integer atom index."
                )
            counts[site] += 1
        if not counts:
            raise ValueError(f"Fragment '{name}' has no atoms.")
        outside = counts.keys() - expected
        if outside:
            raise ValueError(
                f"Fragment '{name}' has atom indices outside 1..{atom_count}: {_atom_numbers(outside)}."
            )
        repeated = [site for site, count in counts.items() if count > 1]
        if repeated:
            raise ValueError(
                f"Repeated atom indices in fragment '{name}': {_atom_numbers(repeated)}."
            )
        if name == "all":
            missing = expected - counts.keys()
            if missing:
                raise ValueError(
                    f"Full system 'all' is missing atom indices: {_atom_numbers(missing)}."
                )
            continue
        for site in counts:
            if site in owners:
                raise ValueError(
                    f"Atom {site + 1} belongs to both '{owners[site]}' and '{name}'."
                )
            owners[site] = name
        component_charges[name] = _charge(name, charges.get(name, 0))

    if not component_charges:
        raise ValueError("Add the physical fragments of the system.")
    missing = expected - owners.keys()
    if missing:
        raise ValueError(
            f"Atom indices missing from the physical fragments: {_atom_numbers(missing)}."
        )
    total = sum(component_charges.values())
    full = _charge("all", charges.get("all", total))
    if not isclose(total, full, rel_tol=0, abs_tol=1e-12):
        raise ValueError(
            f"Fragment charges sum to {total:+g}; the full-system charge is {full:g}."
        )
    return {**component_charges, "all": full}


def _charge(name, value):
    try:
        charge = float(value)
    except (TypeError, ValueError):
        charge = float("nan")
    if not isfinite(charge):
        raise ValueError(f"Fragment '{name}' needs a finite numeric charge.")
    return int(charge) if charge.is_integer() else charge
