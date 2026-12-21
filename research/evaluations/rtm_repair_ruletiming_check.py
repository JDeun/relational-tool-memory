"""R7362. Independently check the per-slot edit-volume controls."""

import numpy as np
from rtm_repair_ruletrust_counts import _peer_law, _weights


def _actual(f, weights):
    """Integrate each final code, retaining joint edits and double disagreements."""
    law = _peer_law(weights, f["category"], f["bins"])
    mass = np.zeros((12, 16, 4, 2))
    edit = np.zeros((12, 16, 2))
    both = np.zeros((16, 1))
    changed = np.zeros((16, 2))
    for before, bit in np.ndindex(4, 2):
        branch = weights[:, before, bit, None, None] * law
        double = f["category"][:, before, bit] == 1
        both[double, 0] += branch[:, double].sum((0, 2))
        dest = f["state"][:, before, bit][..., [4, 0]]
        for after in range(4):
            flow = np.einsum("esk,skp->esp", branch, dest == after)
            mass[:, :, after] += flow
            if before != after:
                edit += flow
                changed[double] += flow[:, double].sum(0)
    # Average joint probabilities across environments before conditioning.
    rate = np.divide(changed, both, where=both > 0, out=np.zeros_like(changed))
    return mass, edit, rate


def _randomized(f, weights, rate):
    """Transport the initial distribution without inspecting any peer counts."""
    mass = np.broadcast_to(weights.sum(-1)[:, None, :, None], (12, 16, 4, 2)).copy()
    volume = np.zeros((12, 16, 2))
    for slot, before, bit in np.ndindex(16, 4, 2):
        category = f["category"][slot, before, bit]
        if category in (0, 3):
            continue
        after = f["aligned"][slot, before, bit]
        probability = rate[slot] if category == 1 else 1.0
        transfer = weights[:, before, bit, None] * probability
        mass[:, slot, before] -= transfer
        mass[:, slot, after] += transfer
        volume[:, slot] += transfer
    return mass, volume


def verify(f, control):
    """Compare both mixtures and ensure each slot's mean edit probability agrees."""
    bins = np.asarray(f["bins"])
    if (
        bins.shape != (136, 2)
        or bins.dtype.kind not in "iu"
        or set(map(tuple, bins)) != {(b, s) for b in range(16) for s in range(16 - b)}
    ):
        raise ValueError("Invalid peer histogram bins")
    for name, shape in (
        ("category", (16, 4, 2)),
        ("aligned", (16, 4, 2)),
        ("state", (16, 4, 2, 136, 5)),
    ):
        x = np.asarray(f[name])
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or not np.isin(x, range(4)).all()
        ):
            raise ValueError(f"Invalid {name}")
    weights = _weights()
    mix, edit, rates = _actual(f, weights)
    shuffled, volume = _randomized(f, weights, rates)
    for name, expected in (
        ("rates", rates),
        ("mix", mix),
        ("shuffled", shuffled),
        ("edit", edit),
        ("volume", volume),
    ):
        if np.shape(control[name]) != expected.shape:
            raise ValueError(f"Invalid shape for {name}")
        np.testing.assert_allclose(control[name], expected, atol=1e-12, rtol=0)
    for mass in (mix, shuffled):
        np.testing.assert_allclose(mass.sum(2), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(edit.mean(0), volume.mean(0), atol=1e-12, rtol=0)
