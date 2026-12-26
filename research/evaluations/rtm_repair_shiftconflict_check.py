"""R7263. Replay the conflict action and matched direct readers path by path."""

import numpy as np

_PATH = (17, 4, 2, 2, 2)
_INTERNAL = np.array([13, 45, 46])
_DIRECT = np.array([[68, 86, 88], [68, 95, 98]])


def _law(mass):
    if (
        mass.shape != (5, 5, 17)
        or mass.dtype.kind != "f"
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or (abs(mass.sum(-1, dtype=float) - 1) > 1e-12).any()
    ):
        raise ValueError("Invalid calibration probabilities")
    # Average over persistence only after conditioning both the calibration
    # count and the target errors on that same persistence level.
    prob = np.zeros(_PATH)
    for k, w, v, first, second in np.ndindex(_PATH):
        for j in range(5):
            c = j / 4
            repeat = c * (first == second) + (1 - c) * (0.8, 0.2)[second]
            prob[k, w, v, first, second] += (
                mass[0, j, k]
                * (0.7, 0.1, 0.1, 0.1)[w]
                * (0.8, 0.2)[first]
                * repeat
                / 10
            )
    return prob.ravel()


def recount(index, bank, state, mass, original, trigger):
    """Return per-operation accuracy and unconditional contributions by final state."""
    index, bank, state, mass, original, trigger = map(
        np.asarray, (index, bank, state, mass, original, trigger)
    )
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or side")
    group, lang, side = index.astype(np.int64).T
    slots = 2 * group + lang
    if (np.bincount(slots, minlength=16) != 8).any():
        raise ValueError("Expected eight tickets per language and operation")
    if (
        bank.shape != (2, 4, 395, 128)
        or bank.dtype.kind not in "iuf"
        or not np.isin(bank, (-1, 0, 1)).all()
        or state.shape != (*_PATH, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
        or original.shape != (2, *_PATH, 128)
        or original.dtype.kind not in "iu"
        or not np.isin(original, range(3)).all()
        or trigger.shape != original.shape
        or trigger.dtype.kind != "b"
    ):
        raise ValueError("Invalid readers, final labels or actions")

    law = _law(mass)
    groups = np.zeros((8, 2, 248))
    changes = np.zeros((2, 2, 4))
    for m, t in np.ndindex(2, 128):
        final = state[..., slots[t]].ravel().astype(np.int64)
        mode = original[m, ..., t].ravel()
        use = trigger[m, ..., t].ravel()
        points = (1 + (1 - 2 * side[t]) * bank[m, :, :, t].astype(float)) / 2
        old = points[final, _INTERNAL[mode]]
        always = points[final, 150]
        new = np.where(use, always, old)
        scores = np.stack(
            (
                new,
                old,
                np.where(use, points[final, 149], old),
                np.where(use, points[final, 151], old),
                always,
            )
        )
        dest = groups[group[t], m]
        dest[:5] += scores @ law

        # All 243 direct readers coincide off the trigger. On it, sum path
        # weights by final orientation before looking up their distinct votes.
        fallback = points[final, _DIRECT[m, mode]]
        by_state = np.bincount(final, weights=law * use, minlength=4)
        dest[5:] += np.dot(law * ~use, fallback) + by_state @ points[:, 152:]

        diff = new - old
        events = np.stack((use, new != old, np.maximum(diff, 0), np.maximum(-diff, 0)))
        for damaged, mask in enumerate((final == 0, final != 0)):
            changes[m, damaged] += events @ (law * mask)
    return groups / 16, changes / 128
