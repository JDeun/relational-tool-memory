"""R8142. Replay frozen service decisions by indexing every recorder and display."""

import numpy as np

_TOTAL = 32 * 32 * 8 * 2


def _validate(truth, target, states, amount):
    for name, x, shape, low, high in (
        ("truth", truth, (1024, 8), 0, 3),
        ("target", target, (32, 4, 2), 6, 7),
        ("states", states, (1024, 8, 25), 0, 3),
        ("amount", amount, (2, 2, 32, 4, 2, 2, 22), 6, 7),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)


def _recount(truth, target, states, amount):
    # Encode the two requests together. A correct display requires both bits.
    answers = ((target[..., 0] - 6) * 2 + target[..., 1] - 6).astype(np.uint8)
    chosen = ((amount[..., 0, :] - 6) * 2 + amount[..., 1, :] - 6).astype(np.uint8)
    actual = truth.reshape(32, 256)
    inferred = states.reshape(32, 256, 25)
    hits = np.empty((2, 2, 32, 25, 22), dtype=np.int64)
    for pair in range(32):
        expected = answers[pair, actual[pair]]
        # Index predictions only with the inferred states, never with truth.
        proposals = np.take(chosen[:, :, pair], inferred[pair], axis=2)
        correct = proposals == expected[None, None, :, None, None, None]
        hits[:, :, pair] = correct.sum(axis=(2, 4))
    return hits


def _advantages(hard):
    rivals = np.concatenate(
        (hard[..., 12, :1], hard[..., 6, :1], hard[..., 18, 1:4], hard[..., 18, 8:]),
        axis=-1,
    )
    differences = hard[..., 18, :1] - rivals

    def aggregate(samples):
        # A fresh minimum over the 14 differences selects the best direct
        # method on the entire draw, never separately for each service pair.
        total = samples.sum(axis=-2)
        best = total[..., 5:].min(axis=-1, keepdims=True)
        return np.concatenate((total[..., :5], best), axis=-1) / _TOTAL

    rng = np.random.default_rng(814002)
    draw = rng.integers(16, size=(4096, 2, 16))
    draw[:, 1] += 16
    samples = [
        aggregate(differences[:, block.reshape(-1, 32)]) for block in np.split(draw, 32)
    ]
    limits = np.quantile(np.concatenate(samples, axis=1), [0.025, 0.975], axis=1)
    return aggregate(differences), limits.transpose(1, 2, 0)


def check(truth, target, h, z):
    """Check state accuracy, display-level success, intervals and both gates."""
    states, amount = h["states"], h["amount"]
    _validate(truth, target, states, amount)
    by_pair = _recount(truth, target, states, amount)
    counts = by_pair.sum(axis=2)
    delta, interval = _advantages(by_pair[:, 1])
    passed = (delta >= [0.03, 0.005, 0.02, 0.02, 0.02, 0.02]) & (interval[..., 0] > 0)
    expected = {
        "byPair": by_pair,
        "counts": counts,
        "rate": counts / _TOTAL,
        "stateCounts": (states == truth[..., None]).sum(axis=(0, 1)),
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :2].all(axis=1),
        "internal": passed.all(axis=1),
    }
    for name, ref in expected.items():
        if ref.dtype.kind == "f":
            np.testing.assert_allclose(
                z[name], ref, strict=True, rtol=0, atol=1e-12, err_msg=name
            )
        else:
            if z[name].dtype.kind != ref.dtype.kind:
                raise ValueError(name)
            np.testing.assert_array_equal(z[name], ref, err_msg=name)
    return {name: expected[name] for name in ("counts", "delta", "interval")}
