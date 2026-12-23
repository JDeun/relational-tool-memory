"""R9051. Replay the 48 independent graph pairs and audit restart decisions."""

import numpy as np
from rtm_repair_memodaysignshift_verify import _targets


def _intervals(per_graph):
    """Draw 48 paired graphs at once and interpolate the sorted total gains."""
    draws = np.random.default_rng(905005).integers(48, size=(4096, 48))
    weights = np.stack([np.bincount(row, minlength=48) for row in draws])
    gains = per_graph[:, :1] - per_graph
    ordered = np.sort(gains @ weights.T, axis=-1)
    ci = np.empty((4, 6, 2))
    for end, tail in enumerate((1, 39)):
        i, rem = divmod(4095 * tail, 40)
        ci[..., end] = ((40 - rem) * ordered[..., i] + rem * ordered[..., i + 1]) / (
            40 * 48
        )
    return ci


def _gates(delta, ci):
    restart_gain = delta[2, 1] >= 0.75 and ci[2, 1, 0] > 0
    preserved = min(delta[0, 1], delta[1, 1], delta[2, 2]) >= -0.25
    passed = restart_gain and preserved
    strong = passed and delta[2, 4] >= 0.5 and ci[2, 4, 0] > 0
    return np.asarray(passed), np.asarray(strong)


def _recompute(pred):
    if (
        pred.shape != (4, 48, 6, 2, 128, 8)
        or pred.dtype.kind not in "iu"
        or not np.isin(pred, (0, 1)).all()
    ):
        raise ValueError("Expected binary integer predictions for each twin and graph")
    per_graph = np.empty((4, 6, 48))
    for j in range(48):
        base = 90470000 + 1000 * j
        for c in range(4):
            target, _ = _targets(base, c)
            correct = np.count_nonzero(pred[c, j] == target, axis=(1, 2, 3))
            per_graph[c, :, j] = 8 * correct / (2 * 128)
    hits = per_graph.mean(-1)
    delta = (per_graph[:, :1] - per_graph).mean(-1)
    ci = _intervals(per_graph)
    passed, strong = _gates(delta, ci)
    return {"hits": hits, "delta": delta, "ci": ci, "passed": passed, "strong": strong}


def check(lock, expected):
    checked = _recompute(lock["pred"])
    if checked.keys() != expected.keys():
        raise ValueError("Missing or unexpected R9050 field")
    for key, value in checked.items():
        actual = np.asarray(expected[key])
        if actual.shape != value.shape or actual.dtype.kind != value.dtype.kind:
            raise ValueError(f"Unexpected R9050 shape or type for {key}")
        if value.dtype.kind == "b":
            np.testing.assert_array_equal(actual, value, strict=True, err_msg=key)
        else:
            np.testing.assert_allclose(
                actual, value, rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=key
            )
    return checked


def report():
    import rtm_repair_memodaysignreset_data as data

    checked = check(data.read(9049), data.read(9050))
    return {
        "run": 9051,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9047, 9049, 9050)],
        "layout": "Replayed four conditions for 48 graph seeds with twin-paired monitor labels, bootstrap intervals and registered restart gates.",
    }, {
        "reproduced": np.ones(4, dtype=bool),
        "passed": checked["passed"],
        "strong": checked["strong"],
    }


if __name__ == "__main__":
    import rtm_repair_memodaysignreset_data as data

    data.io.save(data.file(9051, "verify"), *report())
