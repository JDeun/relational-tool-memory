"""R6746. Rebuild both directions of each history exchange from frozen margins."""

import numpy as np
import rtm_repair_crossbody_score as crossed
import rtm_repair_swapcheck_score as src

io, PINS = src.io, src.PINS
DEST = src.file(6746, "verify")


def _pairs(pair):
    if pair.shape != (2, 4, 2) or pair.dtype.kind not in "iu":
        raise ValueError("Invalid path pairs")
    rng = np.random.default_rng(674501)
    for parity in range(2):
        order = np.arange(parity, 16, 2)
        np.testing.assert_array_equal(np.sort(pair[parity].ravel()), order)
        rng.shuffle(order)
        np.testing.assert_array_equal(pair[parity].ravel(), order)


def _controls(metric):
    """No path effect is possible without a write or without history."""
    for block in (metric[:, :, 3], metric[:, :, :, 0], metric[:, :, :, 6]):
        np.testing.assert_array_equal(block[..., 0], block[..., 1])
        np.testing.assert_array_equal(block[..., 2:], 0)


def _replay(margin, active, edge, pair):
    if (
        margin.shape != (2, 7, 18, 2, 48, 4, 2, 16)
        or not np.isfinite(margin).all()
        or active.shape != (4, 18, 2, 48)
        or active.dtype.kind != "b"
        or not active[2].all()
        or active[3].any()
        or edge.shape != (48, 4, 2, 16)
        or not np.isfinite(edge).all()
    ):
        raise ValueError("Invalid frozen choices, gates or reward weights")
    out = np.empty((2, 4, 7, 4, 2, 16, 4))
    for members in pair.reshape(8, 2):
        # Keep the two paths together. Only the answer changes places.
        raw = np.take(margin[:, :, 14:18], members, axis=-1)
        action = np.sign(raw).astype(np.int8)
        for gate in range(4):
            enabled = active[gate, 14:18, ..., None, None, None]
            chosen = np.where(enabled, action, action[:, :1])
            repair = chosen[:, :, :, 0]
            text = chosen[:, :, :, 1]
            flip = (text[..., 0] != text[..., 1]).mean((2, 3))
            for i, path in enumerate(members):
                # Convert the original path's signed edge to two probabilities.
                # A tied repair splits the two rewards equally.
                p = (1.0 + edge[..., path]) / 2
                chance = np.where(repair > 0, p[..., None], 1.0 - p[..., None])
                chance = np.where(repair == 0, 0.5, chance)
                reward = (0.4 + 0.4275 * chance).mean((2, 3))
                own, other = reward[..., i], reward[..., 1 - i]
                out[:, gate, :, :, :, path] = np.stack(
                    (own, other, own - other, flip), -1
                )
    return out


def report():
    def load(n, label):
        path = io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-crossbody-{label}.json"
        return io.load(path, PINS[n])

    scored = io.load(src.DEST, PINS[6745])
    pair, metric = scored["pair"], scored["metric"]
    _pairs(pair)
    if metric.shape != (2, 2, 4, 7, 4, 2, 16, 4) or not np.isfinite(metric).all():
        raise ValueError("Missing exchange scores")
    _controls(metric)
    edge = crossed.targets(load(6672, "data"))[0]
    active = load(6677, "policy")["active"]
    original = load(6678, "score")["metric"]
    if active.shape != (2, 4, 18, 2, 48) or original.shape != (
        2,
        2,
        4,
        7,
        18,
        4,
        2,
        16,
        4,
    ):
        raise ValueError("Invalid crossed reference")
    own = original[:, :, :, :, 14:18, ..., 0].mean(4)
    expected = np.stack(
        [
            _replay(load(6675 + j, "apply-" + name)["margin"], active[j], edge, pair)
            for j, name in enumerate(("qwen", "gemma"))
        ]
    )
    _controls(expected)
    np.testing.assert_allclose(metric, expected, rtol=0, atol=1e-12, equal_nan=False)
    np.testing.assert_allclose(metric[..., 0], own, rtol=0, atol=1e-12, equal_nan=False)
    return {
        "run": 6746,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6596, 6598, 6672, 6675, 6676, 6677, 6678, 6745)],
        "layout": "Maximum absolute replay errors by model and metric, and own-reward discrepancy from R6678 by model. Checks both directions of each pair with the original outcome weights and exact null effects for off, empty and disabled gates.",
    }, {
        "metricError": np.abs(metric - expected).max(axis=(1, 2, 3, 4, 5, 6)),
        "ownError": np.abs(metric[..., 0] - own).max(axis=(1, 2, 3, 4, 5, 6)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
