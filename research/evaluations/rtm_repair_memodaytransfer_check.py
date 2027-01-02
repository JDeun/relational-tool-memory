"""R8753. Replay the locker policies and intervention choices without SQL."""

import numpy as np


def _orders(rng, n):
    left = rng.integers(8, size=64 * n)
    gaps = rng.integers(1, 8, size=64 * n)
    return np.column_stack((left, np.remainder(left + gaps, 8))).reshape(64, n, 2)


def _verify(actual, expected):
    if set(actual) != set(expected):
        raise ValueError(f"Unexpected or missing fields: {set(actual) ^ set(expected)}")
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], value, strict=True, err_msg=key)


def check_service(obs, labels, seed=875301, ties=875302):
    """Recreate all public arrays and evaluation labels from the two seeds."""
    rng = np.random.default_rng(seed)
    # Each shuffled index selects one of four copies of either source bit.
    shuffled = np.stack([rng.permutation(8) for _ in range(16)]) // 4
    old, changed = shuffled.reshape(2, 64)
    flip = np.zeros(64, dtype=np.int64)
    flip[np.flatnonzero(changed)] = rng.integers(2, size=32)
    source = (old + flip) % 2

    past = _orders(rng, 2)
    noisy = rng.random(128).reshape(64, 2) < 0.20
    recorded = np.where(noisy, 1 - old[:, None], old[:, None])
    assigned = np.take_along_axis(past, recorded[..., None], axis=-1)
    histories = np.concatenate((past, assigned), axis=-1)
    future = _orders(rng, 4)
    diagnostic = _orders(rng, 1)[:, 0]
    target = np.take_along_axis(future, source[:, None, None], axis=-1)[..., 0]

    # A version change and historical disagreement tie even when both hold.
    # Freeze positions for all arms before applying any diagnostic outcomes.
    tie_rng = np.random.default_rng(ties)
    conflict = recorded[:, 0] != recorded[:, 1]
    calls = np.zeros((3, 64), dtype=np.int64)
    for start in range(0, 64, 8):
        order = (start + tie_rng.permutation(8)).tolist()
        ranked = sorted(order, key=lambda i: not (changed[i] or conflict[i]))
        disputed = sorted(order, key=lambda i: not conflict[i])
        for arm, priority in enumerate((ranked, disputed, order)):
            calls[arm, priority[:3]] = 1

    probe = np.full((3, 64, 3), -1, dtype=np.int64)
    choice = np.broadcast_to(recorded[:, 0], (3, 64)).copy()
    arm, policy = np.nonzero(calls)
    probe[arm, policy, :2] = diagnostic[policy]
    probe[arm, policy, 2] = diagnostic[policy, source[policy]]
    choice[arm, policy] = source[policy]
    _verify(
        obs,
        {
            "histories": histories,
            "changed": changed,
            "future": future,
            "probe": probe,
            "calls": calls,
            "choice": choice,
        },
    )
    _verify(labels, {"source": source, "target": target, "old": old})
