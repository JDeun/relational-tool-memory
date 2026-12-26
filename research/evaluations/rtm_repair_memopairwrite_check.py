"""R8127. Reconstruct southern answers and check paired scores from committed actions."""

import numpy as np


def _targets(keys, match):
    for value, shape in ((keys, (1536, 8)), (match, (1536,))):
        if (
            value.shape != shape
            or value.dtype.kind not in "biu"
            or not np.isin(value[512:], (0, 1)).all()
        ):
            raise ValueError("Expected binary held-out service observations")
        # Plain and hard requests share the same service observations and mapping.
        np.testing.assert_array_equal(value[512:1024], value[1024:])

    x = keys[512:].astype(np.int64)
    idx = match[512:].astype(np.int64)
    grid = x.reshape(2, 32, 4, 2, 2, 8)
    np.testing.assert_array_equal(grid[..., 1:3], 1)
    np.testing.assert_array_equal(grid[..., 0, :], grid[..., 1, :])
    first = grid[:, :, :, 0, 0]
    np.testing.assert_array_equal(
        grid[:, :, :, 1, 0], first[..., [0, 1, 2, 3, 6, 7, 4, 5]]
    )
    stable = first[..., [0, 1, 2, 3, 4, 6]]
    np.testing.assert_array_equal(stable[:, :, 1:], stable[:, :, :-1])
    states = first[..., 4::2] ^ first[..., 5::2]
    codes = 2 * states[..., 0] + states[..., 1]
    np.testing.assert_array_equal(
        np.sort(codes, axis=-1), np.tile(np.arange(4), (2, 32, 1))
    )
    binding = idx.reshape(2, 32, 4, 2, 2)
    expected = binding[:, :, :1, :1, :1] ^ np.array([[0, 1], [1, 0]])
    np.testing.assert_array_equal(binding, np.broadcast_to(expected, binding.shape))

    rows = np.arange(len(idx))
    changed = x[rows, 4 + 2 * idx] != x[rows, 5 + 2 * idx]
    answer = 6 + (x[:, 0] ^ changed)
    target = answer.reshape(binding.shape)
    np.testing.assert_array_equal(target[..., 0, :], target[..., 1, :])
    return target, changed.reshape(binding.shape)


def _advantage(counts):
    rivals = np.stack(
        (counts[..., 1], counts[..., 2], counts[..., 8:].max(-1), counts[..., 3]),
        axis=-1,
    )
    return (counts[..., :1] - rivals) / 32


def _interval(hard):
    # Use pair multiplicities, keeping the same draws for both models and all
    # methods. Each draw selects its own strongest direct calculation.
    rng = np.random.default_rng(812202)
    draws = rng.integers(16, size=(4096, 2, 16))
    draws[:, 1] += 16
    weights = np.zeros((4096, 32), dtype=np.int64)
    np.add.at(weights, (np.arange(4096)[:, None, None], draws), 1)
    gains = _advantage(weights @ hard.astype(np.int64))
    return np.percentile(gains, [2.5, 97.5], axis=1).transpose(1, 2, 0)


def check(amount, keys, match, score):
    """Independently verify row, provider and uncertainty statistics for R8126."""
    if (
        amount.shape != (2, 2, 32, 4, 2, 2, 22)
        or amount.dtype.kind not in "iu"
        or not np.isin(amount, (6, 7)).all()
    ):
        raise ValueError("Expected one integer quantity per held-out row and method")
    target, changed = _targets(keys, match)
    correct = amount == target[None, ..., None]
    wins = correct.all((3, 4, 5))
    counts = wins.sum(2, dtype=np.int64)
    flipped = amount[..., 6] == (13 - target)
    different = np.broadcast_to(target[..., :1] != target[..., 1:], target.shape)

    def conditional(mask):
        by_condition = []
        for subset in (~mask, mask):
            rows = subset.sum((1, 2, 3, 4))
            hits = (correct & subset[None, ..., None]).sum((2, 3, 4, 5))
            by_condition.append(hits / rows[:, None])
        return np.stack(by_condition, axis=2)

    expected = {
        "wins": wins,
        "counts": counts,
        "accuracy": correct.mean((2, 3, 4, 5)),
        "language": wins.reshape(2, 2, 2, 16, 22).sum(3, dtype=np.int64),
        "languageAccuracy": correct.reshape(2, 2, 2, 256, 22).mean(3),
        "change": conditional(changed),
        "equal": conditional(different),
        "regression": counts[:, 0] - counts[:, 1],
        "plainGap": counts[:, 0, 0] - counts[:, 0, 1],
        "delta": _advantage(counts[:, 1]),
        "interval": _interval(wins[:, 1]),
        "flipCounts": flipped.all((3, 4, 5)).sum(2, dtype=np.int64),
        "flipAccuracy": flipped.mean((2, 3, 4, 5)),
    }
    for name, ref in expected.items():
        value = score[name]
        if ref.dtype.kind == "f":
            np.testing.assert_allclose(
                value, ref, rtol=0, atol=1e-12, strict=True, err_msg=name
            )
        else:
            np.testing.assert_array_equal(value, ref, strict=True, err_msg=name)
    return {name: expected[name] for name in ("counts", "delta", "interval")}
