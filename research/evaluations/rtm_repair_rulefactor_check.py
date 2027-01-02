"""R7347. Independently split outcome support from label-direction evidence."""

import numpy as np
from rtm_repair_ruleprobe_verify_programs import _SIGNS, _pairs, _programs


def _posterior(directions, outcomes, observation, matches):
    """Reweight all ordered programs and condition on each requested result."""
    direct = np.array([z == tuple(observation) for z in outcomes], dtype=int)
    reverse = np.array([z[::-1] == tuple(observation) for z in outcomes], dtype=int)
    possible = (direct + reverse) > 0
    likelihood = np.stack((4 * direct + reverse, direct + 4 * reverse))
    # Averaging the likelihood, not the historical posterior, preserves the
    # original conditional proportions of programs within each direction.
    code = np.array([_SIGNS.index(s) for s in directions])
    mean = np.empty_like(likelihood, dtype=float)
    for i in np.unique(code):
        same = code == i
        mean[:, same] = likelihood[:, same].mean(1, keepdims=True)
    evidence = np.stack(
        (
            np.ones_like(likelihood),
            np.broadcast_to(possible, likelihood.shape),
            mean,
            likelihood,
        ),
        axis=1,
    )
    prior = np.where(code == np.arange(4)[:, None], 7, 1)
    weights = prior[:, None, None, :] * evidence
    # A request may be possible under both tools. Count both matching masses.
    a, b = (weights @ matches[:, j] for j in (0, 1))
    values = np.divide(a - b, a + b, out=np.zeros_like(a), where=a + b > 0)
    support = matches[possible].any(axis=(0, 1))
    fallback = np.where(support, values[:, :, 3], values[:, :, 0])
    score = np.concatenate((values, fallback[:, :, None]), axis=2).swapaxes(2, 3)
    return score, support, int(possible.sum())


def verify(data, f):
    """Reconstruct all four probe worlds without reading query answer labels."""
    from rtm_repair_ruleprobe_tools import execute

    route = np.asarray(data["index"])[:, :2]
    if (
        route.shape != (128, 2)
        or route.dtype.kind not in "iu"
        or not np.isin(route[:, 0], range(8)).all()
        or not np.isin(route[:, 1], (0, 1)).all()
    ):
        raise ValueError("Invalid request routing")
    slots = route @ np.array([2, 1])
    if not np.array_equal(np.sort(slots), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced request routing")
    for key, shape in (
        ("observed", (16, 4, 2)),
        ("score", (4, 4, 2, 128, 5)),
        ("supported", (4, 128)),
        ("survivors", (4, 16)),
    ):
        if f[key].shape != shape:
            raise ValueError(f"Invalid shape for {key}")
    if f["supported"].dtype.kind != "b" or f["survivors"].dtype.kind not in "iu":
        raise ValueError("Expected a support mask and integer survivor counts")
    scores = np.empty((4, 4, 2, 128, 5))
    supported = np.empty((4, 128), bool)
    survivors = np.empty((4, 16), int)
    for slot in range(16):
        pairs = _pairs(data["historyExample"][4 * slot : 4 * slot + 4])
        directions = [s for _, _, s in pairs]
        current = slots == slot
        matches = np.empty((len(pairs), 2, current.sum()), bool)
        for j, (x, y) in enumerate(data["example"][current]):
            results = _programs(x)
            matches[:, :, j] = [(results[u] == y, results[v] == y) for u, v, _ in pairs]
        for probe, x in enumerate(data["probes"][slot]):
            observation = tuple(execute(slot // 2, side, x) for side in (0, 1))
            np.testing.assert_array_equal(f["observed"][slot, probe], observation)
            results = _programs(x)
            outcomes = [(results[u], results[v]) for u, v, _ in pairs]
            score, support, survivors[probe, slot] = _posterior(
                directions, outcomes, observation, matches
            )
            scores[probe][:, :, current] = score
            supported[probe, current] = support
    np.testing.assert_array_equal(f["survivors"], survivors)
    np.testing.assert_array_equal(f["supported"], supported)
    np.testing.assert_allclose(f["score"], scores, rtol=0, atol=1e-12)
    return float(np.max(abs(f["score"] - scores)))
