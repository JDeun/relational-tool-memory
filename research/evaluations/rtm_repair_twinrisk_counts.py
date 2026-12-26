"""R7224. Independent archive frequencies under equal disagreement rates."""

import numpy as np
from rtm_repair_latepair_counts import _points

_PRIOR = np.array([7, 1, 1, 1], dtype=np.int64)
# In units of 1/200 each unmatched error has mass 16. Set the marginals
# to p by moving counts between the two matched outcomes.
_ERRORS = np.array(
    [[[184 - j, 16], [16, j - 16]] for j in (20, 25, 40, 55, 60, 70)], dtype=np.int64
)
_UNIT = 10 * 2 * 200


def rates(index, bank, state, mass):
    """Return per-group accuracy and the fraction of incorrect stored labels."""
    index, bank, state, mass = map(np.asarray, (index, bank, state, mass))
    if (
        state.shape != (153, 4, 2, 2, 2, 4, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid final archive states")
    if (
        mass.shape != (6, 153)
        or mass.dtype.kind != "f"
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or (abs(mass.sum(-1, dtype=float) - 1) > 1e-12).any()
    ):
        raise ValueError("Invalid trusted calibration probabilities")
    points = _points(bank, (2, 4, 149, 128), index)
    # Retain the calibration index through the exact sum over all 32
    # combinations of initial world, inspected variant and error flags.
    events = np.eye(4, dtype=np.int8)[state]
    counts = np.einsum("w,pbt,kwvbtasf->pkasf", _PRIOR, _ERRORS, events, dtype=np.int64)
    if not (counts.sum(-1) == _UNIT).all():
        raise ValueError("Incorrect archive count")
    weights = np.einsum("pk,pkasf->pasf", mass, counts, dtype=np.float64)
    wrong = np.einsum("pasf,f->pa", weights, [0, 2, 1, 1]) / (32 * _UNIT)
    # Each operation pair has 16 requests, scored in half-points. Both
    # languages contribute equally to the retained group's accuracy.
    slots = np.einsum("pasf,mfrs->spmar", weights, points)
    groups = (slots[::2] + slots[1::2]) / (32 * _UNIT)
    return groups, wrong
