"""R8284. Ask the earliest question that separates the two leading rules."""

from itertools import combinations

import numpy as np
import rtm_repair_memopair_data as p
import rtm_repair_memopairall_policy as prior
from rtm_repair_memopair_support import table

io, PINS = p.io, p.PINS
REG = "06b8f2a7c688372a869e5d3b6969a94544a872d6"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopairtop-{label}.json"


DEST = file(8284, "policy")


def predict(sim, observed, choice):
    """Freeze the new diagnostic and both possible replies before any lookup."""
    sim, observed, choice = map(np.asarray, (sim, observed, choice))
    if (
        sim.ndim != 2
        or sim.shape[1] != 80
        or sim.dtype != np.float64
        or not np.isfinite(sim).all()
        or (np.abs(sim) > 1 + 1e-12).any()
    ):
        raise ValueError("Expected finite float64 cosines to 80 records")
    n = len(sim)
    if (
        observed.shape != (n, 80, 8)
        or observed.dtype.kind not in "biu"
        or not np.isin(observed, (0, 1)).all()
    ):
        raise ValueError("Expected eight binary outcomes per observed record")
    if (
        choice.shape != (n,)
        or choice.dtype.kind not in "iu"
        or not ((0 <= choice) & (choice < 8)).all()
    ):
        raise ValueError("Expected a previous diagnostic state for each request")

    rules = table()
    distance = (observed[:, :, None, :] != rules).sum(axis=-1)
    nearest = distance == distance.min(axis=2, keepdims=True)
    # Every record contributes its full weight, shared across its tied rules.
    votes = nearest / nearest.sum(axis=2, keepdims=True)
    kernel = np.exp(16 * (sim - sim.max(axis=1, keepdims=True)))
    support = (kernel[:, None, :] @ votes)[:, 0]
    mass = support / support.sum(axis=1, keepdims=True)
    # A stable descending sort resolves exact ties by the original rule order.
    top = np.argsort(-support, axis=1, kind="stable")[:, :2]
    probe = (rules[top[:, 0]] != rules[top[:, 1]]).argmax(axis=1)
    best = np.empty((n, 2), dtype=np.int64)
    noisy = np.empty((n, 2, 2), dtype=np.int64)
    for reply in (0, 1):
        agrees = rules[:, probe].T == reply
        best[:, reply] = np.where(agrees, support, -np.inf).argmax(axis=1)
        for i, state in enumerate((choice, probe)):
            likelihood = np.where(rules[:, state].T == reply, 0.9, 0.1)
            # The posterior normalizer is common to all eight candidates.
            noisy[:, i, reply] = (support * likelihood).argmax(axis=1)
    return {"choice": probe, "mass": mass, "best": best, "noisy": noisy}


def collect(sim, truth, choices):
    """Generate the 28 R8281 corruptions separately from the decision function."""
    if truth.shape != (80, 8) or not np.isin(truth, (0, 1)).all():
        raise ValueError("Expected 80 intact binary profiles in the simulator")
    if choices.shape != (28, len(sim)):
        raise ValueError("Expected the 28 prior diagnostic vectors")
    rows = np.arange(len(sim))
    closest = sim.argmax(axis=1)
    results = []
    for pair, choice in zip(combinations(range(8), 2), choices, strict=True):
        observed = np.broadcast_to(truth, (len(sim), 80, 8)).astype(np.int64)
        observed[rows[:, None], closest[:, None], list(pair)] ^= 1
        results.append(predict(sim, observed, choice))
    return prior.stack(results)


def report():
    d = io.load(p.DEST, PINS[8272])
    previous = io.load(prior.DEST, PINS[8281])
    results = []
    for j, name in enumerate(p.MODELS):
        sim = io.load(p.file(8273 + j, name), PINS[8273 + j])["sim"]
        results.append(collect(sim, d["archiveTruth"], previous["choice"][j]))
    return {
        "run": 8284,
        "registration": REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274, 8281)],
        "layout": "Model, 28 damage pairs in R8281 order, wording. Best rules by exact reply to the new diagnostic. Noisy rules by old/new diagnostic and reported reply.",
    }, prior.stack(results)


if __name__ == "__main__":
    io.save(DEST, *report())
