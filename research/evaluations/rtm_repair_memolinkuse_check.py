"""R8160. Replay joint quantities by indexing each service, time and display."""

import numpy as np

_TOTAL = 8192 * 2 * 2


def _validate(truth, target, state, amount):
    for name, x, shape, low, high in (
        ("truth", truth, (8192, 2), 0, 3),
        ("target", target, (32, 4, 2), 6, 7),
        ("state", state, (8192, 21, 2), 0, 3),
        ("amount", amount, (2, 2, 32, 4, 2, 2, 26), 6, 7),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)


def _recount(truth, target, state, amount):
    # Pack both requested quantities into one code. A single incorrect
    # quantity then suffices to make the entire display fail.
    answers = (2 * (target[..., 0] == 7) + (target[..., 1] == 7)).astype(np.uint8)
    actions = (2 * (amount[..., 0, :] == 7) + (amount[..., 1, :] == 7)).astype(np.uint8)
    index = state.astype(np.intp, copy=False).reshape(32, 256, 21, 2)
    actual = truth.reshape(32, 256, 2)
    hits = np.empty((2, 2, 32, 21, 2, 26), dtype=np.int64)
    for g in range(32):
        # Only the inferred state selects a frozen action. The true state
        # selects the scoring key for the same recorder and time.
        chosen = np.take(actions[:, :, g], index[g], axis=2)
        expected = answers[g, actual[g]]
        right = chosen == expected[None, None, :, None, :, None, None]
        hits[:, :, g] = right.sum(axis=(2, 5))
    by_pair = hits.sum(axis=4)
    times = hits.sum(axis=2).swapaxes(2, 3)
    return by_pair, times


def _compare(hard):
    rivals = np.concatenate(
        (hard[..., 10, :1], hard[..., 0, 2:5], hard[..., 0, 9:]), axis=-1
    )
    gaps = hard[..., 0, :1] - rivals

    def reduce_direct(total):
        # A single direct rule competes over each entire resample.
        strongest = total[..., 4:].min(axis=-1, keepdims=True)
        return np.concatenate((total[..., :4], strongest), axis=-1) / _TOTAL

    rng = np.random.default_rng(815802)
    draw = rng.integers(16, size=(4096, 2, 16))
    draw[:, 1] += 16
    weights = np.zeros((4096, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None, None], draw), 1)
    bootstrap = reduce_direct(weights @ gaps)
    interval = np.percentile(bootstrap, [2.5, 97.5], axis=1).transpose(1, 2, 0)
    return reduce_direct(gaps.sum(axis=1)), interval


def check(truth, target, h, z):
    """Verify R8159 paired counts, uncertainty and both preregistered gates."""
    state, amount = h["state"], h["amount"]
    _validate(truth, target, state, amount)
    by_pair, times = _recount(truth, target, state, amount)
    counts = by_pair.sum(axis=2)
    delta, interval = _compare(by_pair[:, 1])
    passed = (delta >= [0.05, 0.02, 0.02, 0.02, 0.02]) & (interval[..., 0] > 0)
    expected = {
        "byPair": by_pair,
        "times": times,
        "counts": counts,
        "rate": counts / _TOTAL,
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :2].all(axis=1),
        "internal": passed.all(axis=1),
    }
    for name, ref in expected.items():
        if ref.dtype.kind == "f":
            np.testing.assert_allclose(
                z[name], ref, strict=True, atol=1e-12, rtol=0, err_msg=name
            )
        else:
            if z[name].shape != ref.shape or z[name].dtype.kind != ref.dtype.kind:
                raise ValueError(name)
            np.testing.assert_array_equal(z[name], ref, err_msg=name)
    return {name: expected[name] for name in ("counts", "delta", "interval")}
