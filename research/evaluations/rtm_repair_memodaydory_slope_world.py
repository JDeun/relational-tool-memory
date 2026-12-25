"""Paired synthetic histories with grouped sign errors and future drift."""

import numpy as np


def worlds(seed, n):
    """Yield (name, truth, observed, future) for seven matched conditions.

    Each history has shape [n,8,4,16]. Its four contributions per group
    already combine translations. Future sums have shape [n,16]. All
    returned arrays are isolated int64 copies. Conditions share the same
    underlying episodes and must not be counted as independent samples.
    """
    for value, minimum in ((seed, 0), (n, 1)):
        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or int(value) < minimum
        ):
            raise ValueError("Expected a nonnegative integer seed and a positive count")
    return _generate(np.random.default_rng(int(seed)), int(n))


def _generate(rng, n):
    latent = rng.integers(0, 2, size=(n, 16), dtype=np.int64) * 2 - 1
    history = rng.integers(-2, 3, size=(n, 8, 4, 16), dtype=np.int64)
    history += latent[:, None, None, :]
    fresh = rng.integers(-2, 3, size=(n, 4, 16), dtype=np.int64)
    future = (latent[:, None, :] + fresh).sum(axis=1)
    episode = np.arange(n)
    j = rng.integers(0, 8, size=n, dtype=np.int64)
    k = (j + rng.integers(1, 8, size=n, dtype=np.int64)) % 8

    for name in (
        "clean",
        "one",
        "largeClean",
        "largeWrong",
        "otherWrong",
        "twoWrong",
        "drift",
    ):
        truth = history.copy()
        if name not in ("clean", "one"):
            truth[episode, j] *= 8
        observed = truth.copy()
        if name in ("one", "largeWrong", "twoWrong"):
            observed[episode, j] *= -1
        if name in ("otherWrong", "twoWrong"):
            observed[episode, k] *= -1
        yield name, truth, observed, -future if name == "drift" else future.copy()
