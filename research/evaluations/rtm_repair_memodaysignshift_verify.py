"""R9046. Independent replay of twin target bits and signed edge agreement."""

from itertools import combinations

import numpy as np


def _graph(seed):
    rng = np.random.default_rng(seed)
    return rng.permutation(np.arange(8) // 4), 2 * rng.integers(2, size=8) - 1


def _targets(base, condition):
    """Replay the registered graph and both service faults without reading a score."""
    if condition == 2:
        sector, signs = _graph(base + 3)
    else:
        sector, signs = _graph(base + 1)
        if condition in (1, 3):
            flips = np.random.default_rng(base + 2)
            for k in (0, 1):
                signs[flips.choice(np.flatnonzero(sector == k))] *= -1
    edges = np.outer(signs, signs)
    edges[sector[:, None] != sector] = 0

    rng = np.random.default_rng(base + 100 * (condition + 1) + 12)
    rng.integers(
        2, size=(128, 8, 8), dtype=np.int64
    )  # Common history precedes orientation.
    latent = rng.integers(2, size=(128, 2), dtype=np.int64)
    high, low = (0.35, 0.15) if condition == 3 else (0.45, 0.05)
    u = rng.random((128, 8)) < high
    v = rng.random((128, 8)) < low
    # In each twin exactly one of the two roles takes the high-rate draw.
    monitor_high = latent[:, sector] == (signs > 0)
    service = np.where(monitor_high, v, u)
    monitor = np.where(monitor_high, u, v)
    return np.stack((monitor, service)), edges


def _intervals(per_structure):
    """Bootstrap all methods with the same 24 cluster multiplicities."""
    draws = np.random.default_rng(904505).integers(24, size=(4096, 24))
    weights = np.stack([np.count_nonzero(draws == k, axis=1) for k in range(24)])
    gains = per_structure[:, :1] - per_structure
    ordered = np.sort(gains @ weights, axis=-1)
    ci = np.empty((4, 6, 2))
    for end, tail in enumerate((1, 39)):
        i, r = divmod(4095 * tail, 40)
        ci[..., end] = ((40 - r) * ordered[..., i] + r * ordered[..., i + 1]) / (
            40 * 24
        )
    return ci


def _gates(delta, ci):
    benefit = (delta[1] >= 1) & (ci[1, :, 0] > 0)
    passed = benefit[1:3].all() and delta[0, 1] >= -0.5
    return np.asarray(passed), np.asarray(passed and benefit[3:].all())


def _recompute(lock):
    pred, matrix = lock["pred"], lock["matrix"]
    if (
        pred.shape != (4, 24, 6, 2, 128, 8)
        or pred.dtype != np.int64
        or not np.isin(pred, (0, 1)).all()
    ):
        raise ValueError(
            "Expected binary int64 fault predictions by condition, graph, arm and twin"
        )
    if (
        matrix.shape != (4, 24, 6, 8, 8)
        or matrix.dtype != np.float64
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Expected finite float64 relationship matrices")

    per_structure = np.empty((4, 6, 24))
    edge_count = np.zeros((4, 6), dtype=np.int64)
    for c in range(4):
        for k in range(24):
            target, edge = _targets(90420000 + 1000 * k, c)
            correct = np.count_nonzero(pred[c, k] == target, axis=(1, 2, 3))
            per_structure[c, :, k] = 8 * correct / (2 * 128)
            for a, b in combinations(range(8), 2):
                value = matrix[c, k, :, a, b]
                estimate = np.where(value > 0.5, 1, np.where(value < -0.5, -1, 0))
                edge_count[c] += estimate == edge[a, b]
    hits = per_structure.mean(-1)
    delta = hits[:, :1] - hits
    ci = _intervals(per_structure)
    passed, strong = _gates(delta, ci)
    return {
        "hits": hits,
        "delta": delta,
        "ci": ci,
        "edge": edge_count / (24 * 28),
        "passed": passed,
        "strong": strong,
    }


def check(lock, expected):
    checked = _recompute(lock)
    if checked.keys() != expected.keys():
        raise ValueError("Missing or unexpected R9045 field")
    for key, value in checked.items():
        actual = np.asarray(expected[key])
        if actual.shape != value.shape or actual.dtype.kind != value.dtype.kind:
            raise ValueError(f"Unexpected R9045 shape or type for {key}")
        if value.dtype.kind == "b":
            np.testing.assert_array_equal(actual, value, strict=True, err_msg=key)
        else:
            np.testing.assert_allclose(
                actual, value, rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=key
            )
    return checked


def report():
    import rtm_repair_memodaysignshift_data as data

    checked = check(data.read(9044), data.read(9045))
    return {
        "run": 9046,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9042, 9044, 9045)],
        "layout": "Replayed evaluation worlds and paired graph uncertainty. Strict signed classification over 28 undirected edges.",
    }, {
        "reproduced": np.ones(4, dtype=bool),
        "passed": checked["passed"],
        "strong": checked["strong"],
    }


if __name__ == "__main__":
    import rtm_repair_memodaysignshift_data as data

    data.io.save(data.file(9046, "verify"), *report())
