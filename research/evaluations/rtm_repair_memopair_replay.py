"""Independent reconstruction of two-bit profile damage from visible records."""

import numpy as np

# Bit s is the prediction at canonical state s. For each axis, negative comes
# first. The positive equality rule has bits 0, 3, 4 and 7 set.
_RULES = np.array([0x0F, 0xF0, 0x33, 0xCC, 0x55, 0xAA, 0x66, 0x99], np.uint8)
_TABLE = np.unpackbits(_RULES[:, None], axis=1, bitorder="little")
_ERRORS = np.array([i.bit_count() for i in range(256)], np.uint8)


def _probe(votes):
    probability = (votes / votes.sum(axis=1, keepdims=True)) @ _TABLE
    gap = np.abs(probability - 0.5)
    return (gap <= gap.min(axis=1, keepdims=True) + 1e-12).argmax(axis=1)


def replay(sim, observed):
    """Rebuild probes and support peaks without clean labels or the damage mask."""
    sim, observed = map(np.asarray, (sim, observed))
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
        raise ValueError("Expected eight observed binary integers per record")

    packed = np.packbits(observed.astype(np.uint8), axis=2, bitorder="little")
    distance = _ERRORS[packed ^ _RULES]
    support = distance == distance.min(axis=2, keepdims=True)
    multiplicity = support.sum(axis=2)
    row = np.arange(n)
    top = sim.argmax(axis=1)
    mask = support[row, top].copy()
    weight = np.exp(16 * (sim - sim.max(axis=1, keepdims=True))) / multiplicity
    votes = np.einsum("ij,ijk->ik", weight, support)
    choice = _probe(votes)
    past = _probe(mask)

    peaks = np.empty((n, 5, 8), np.float64)
    penalized = sim - np.log(multiplicity) / 16
    peaks[:, 0] = np.where(support, penalized[..., None], -2.0).max(axis=1)
    peaks[:, 1] = np.where(support, sim[..., None], -2.0).max(axis=1)
    support[row, top] = False
    peers = np.where(support, penalized[..., None], -2.0).max(axis=1)
    peaks[:, 2] = peers
    for bit in (0, 1):
        # Enforce the answer first. Even an answer contradicting every former
        # winner must receive the best supported compatible interpretation.
        allowed = _TABLE[:, past].T == bit
        cost = np.where(allowed, distance[row, top], 9)
        compatible = cost == cost.min(axis=1, keepdims=True)
        value = sim[row, top] - np.log(compatible.sum(axis=1)) / 16
        branch = np.where(compatible, value[:, None], -2.0)
        peaks[:, 3 + bit] = np.maximum(peers, branch)
    return {"mask": mask, "choice": choice, "pastChoice": past, "peaks": peaks}
