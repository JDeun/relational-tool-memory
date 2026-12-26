"""R8281. Value of one exact reply under the retrieval mixture."""

import numpy as np
from rtm_repair_memopair_support import table


def value(sim, observed, choice, past_choice):
    """Return expected maximum rule mass after checking current or nearest past.

    Each binary answer contributes its largest joint mass with a single rule.
    This avoids dividing by a zero-probability answer. The sum cannot exceed
    the top two prior masses: if the same rule wins both answers, its joint
    masses sum to its prior, otherwise each is bounded by its own prior.
    The current check attains the bound if it separates two leading rules,
    but the most balanced state need not separate them.
    """
    sim, observed, choice, past_choice = map(
        np.asarray, (sim, observed, choice, past_choice)
    )
    if (
        sim.ndim != 2
        or sim.shape[1] != 80
        or sim.dtype != np.float64
        or not np.isfinite(sim).all()
        or (np.abs(sim) > 1 + 1e-12).any()
    ):
        raise ValueError("Expected finite float64 cosine similarities to 80 records")
    n = len(sim)
    if (
        observed.shape != (n, 80, 8)
        or observed.dtype.kind not in "iu"
        or not np.isin(observed, (0, 1)).all()
    ):
        raise ValueError("Expected eight binary observations per record")
    for probe in (choice, past_choice):
        if (
            probe.shape != (n,)
            or probe.dtype.kind not in "iu"
            or not ((probe >= 0) & (probe < 8)).all()
        ):
            raise ValueError("Expected one canonical state per wording")

    rules = table()
    rows = np.arange(n)
    index = sim.argmax(axis=1)
    weight = np.exp(16 * (sim - sim[rows, index, None]))
    weight /= weight.sum(axis=1, keepdims=True)
    distance = (observed[:, :, None, :] != rules).sum(axis=-1)
    tied = distance == distance.min(axis=2, keepdims=True)
    local = tied / tied.sum(axis=2, keepdims=True)
    nearest = local[rows, index]
    mass = local * weight[..., None]
    top = mass[rows, index]
    mass[rows, index] = 0
    peers = mass.sum(axis=1)
    prior = peers + top

    result = np.zeros((n, 2), np.float64)
    for reply in (0, 1):
        compatible = rules[:, choice].T == reply
        result[:, 0] += np.where(compatible, prior, 0).max(axis=1)
        # The nearest record's answer is independent of the other profiles.
        match = rules[:, past_choice].T == reply
        probability = (nearest * match).sum(axis=1, keepdims=True)
        joint = probability * peers + match * top
        result[:, 1] += joint.max(axis=1)
    return result
