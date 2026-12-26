"""R7365. Integrate single-slot probe faults and shared faults separately."""

import numpy as np
from rtm_repair_ruletrust_counts import _peer_law, _weights

_SKIPPED = [0, 11]


def _tally(branches, law, paths):
    """Mix historical states, local probes and peer counts by final orientation."""
    shape = (12, 16, 4, paths.shape[-1])
    out = np.empty(shape)
    weights = branches[:, None, :, :, None] * law[:, :, None, None, :]
    for final in range(4):
        out[:, :, final] = np.einsum("eswbk,swbka->esa", weights, paths == final)
    return out


def _conditional(branches, category, bins, full, reference):
    # Conditional on an error mechanism and (if shared) a fixed bit,
    # the observations from the other slots are independent.
    law = _peer_law(branches, category, bins)
    earlier = _tally(branches, law, full)
    available = category.copy()
    available[_SKIPPED] = 3
    reduced = _peer_law(branches, available, bins)
    by_count = _tally(branches, reduced, reference)
    same, swapped = branches.sum(1).T
    counts = np.stack((same**2, 2 * same * swapped, swapped**2), axis=1)
    later = np.einsum("ec,esfc->esf", counts, by_count)
    # Neither skipped slot observed a local probe.
    later[:, _SKIPPED] = branches.sum(2)[:, None, :]
    return np.concatenate((earlier, later[..., None]), axis=-1)


def reduce(old, state):
    """Return final state probabilities for seven policies and both fault modes."""
    category, bins, past = (np.asarray(old[k]) for k in ("category", "bins", "state"))
    state = np.asarray(state)
    if (
        category.shape != (16, 4, 2)
        or past.shape != (16, 4, 2, 136, 5)
        or state.shape != (4, 16, 4, 2, 136)
        or any(
            x.dtype.kind not in "iu" or not np.isin(x, range(4)).all()
            for x in (category, past, state)
        )
        or bins.shape != (136, 2)
        or bins.dtype.kind not in "iu"
        or not np.isin(bins, range(16)).all()
        or (bins.sum(1) > 15).any()
        or len(np.unique(bins, axis=0)) != 136
    ):
        raise ValueError("Invalid category, policy state or peer-count array")
    full = np.concatenate((past, state[0, ..., None]), axis=-1)
    reference = np.moveaxis(state[1:], 0, -1)
    local = _weights()
    independent = _conditional(local, category, bins, full, reference)
    common = np.zeros_like(independent)
    # Draw the shared bit once for peers, local observation and references.
    for bit in (0, 1):
        branches = np.zeros_like(local)
        branches[:, :, bit] = local.sum(2)
        conditional = _conditional(branches, category, bins, full, reference)
        common += local[:, :, bit].sum(1)[:, None, None, None] * conditional
    return np.stack((independent, common))


def groups(index, raw, mix):
    """Average half-credit ties and omit the active post-probe method."""
    index, raw, mix = map(np.asarray, (index, raw, mix))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or raw.shape != (2, 4, 2, 128, 251)
        or not np.isin(raw, (-1, 0, 1)).all()
        or mix.shape != (2, 12, 16, 4, 7)
        or not (mix >= 0).all()
        or not np.allclose(mix.sum(3), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected valid routes, votes and normalized mixtures")
    slot = 2 * index[:, 0] + index[:, 1]
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Expected eight requests per slot")
    chosen = np.delete(raw[:, :, 0], 5, axis=-1)
    correct = np.where(index[:, 2] == 0, 1, -1)[:, None]
    credit = np.where(chosen == 0, 0.5, chosen == correct)
    ordered = credit[:, :, np.argsort(slot)]
    rates = ordered.reshape(2, 4, 16, 8, 250).mean(3)
    by_slot = np.einsum("besfa,mfsr->mbesar", mix, rates)
    return by_slot.reshape(2, 2, 12, 8, 2, 7, 250).mean(4)
