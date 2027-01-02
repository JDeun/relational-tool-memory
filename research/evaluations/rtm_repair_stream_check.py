"""Independent enumeration of audited winners and notice inspection outcomes."""

from itertools import product

import numpy as np


def _binary(values):
    a = np.asarray(values)
    if a.dtype.kind not in "biuf" or not np.isin(a, (0, 1)).all():
        raise ValueError("expected binary inputs")
    return a.astype(bool, copy=False)


def mass(histories):
    """Joint P(history, next winner) in stable, switching and single-change worlds."""
    observed = _binary(histories)
    if observed.ndim != 2 or observed.shape[1] != 6:
        raise ValueError("expected six audited winners per history")
    paths = np.array(list(product((0, 1), repeat=7)), dtype=np.int64)
    flips = paths[:, :-1] != paths[:, 1:]
    n = flips.sum(axis=1)
    # Enumerate all 128 latent paths. The transition to time 4 is the fourth
    # edge. The independent-switch law has transition weights 3/25 and 22/25.
    prior = np.stack(
        (
            n == 0,
            3**n * 22 ** (6 - n),
            (flips == (np.arange(1, 7) == 4)).all(axis=1),
        )
    )
    # Accumulate exact integer numerators, including all seven emissions.
    matches = (observed[:, None, :] == paths[None, :, :6]).sum(axis=-1)
    last = np.where(paths[:, 6, None] == np.arange(2), 4, 1)
    joint = (4**matches)[None] @ (prior[:, :, None] * last)
    denominator = 2 * 5**7 * np.array([1, 25**6, 1], dtype=np.int64)
    return joint / denominator[:, None, None]


def expected(topic, links, choice, law):
    """Integrate success over all histories and winners, retaining the four linkages."""
    topic, links, choice = map(_binary, (topic, links, choice))
    if topic.ndim != 1 or not topic.size:
        raise ValueError("expected a vector of notice topics")
    if links.shape != (4, 2) or len(np.unique(links, axis=0)) != 4:
        raise ValueError("expected all four linkages")
    if choice.shape[-3:] != (len(topic), 4, 64):
        raise ValueError("expected decisions by notice, linkage and history")
    law = np.asarray(law, dtype=np.float64)
    if (
        law.shape != (3, 64, 2)
        or not np.isfinite(law).all()
        or (law < 0).any()
        or not np.allclose(law.sum(axis=(1, 2)), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("expected normalized joint history and winner probabilities")

    # The uninspected operation stays unchanged with probability 7/8 if we
    # inspected the riskier one, and 1/2 otherwise. Winner 1 denotes episode.
    risky = topic[:, None, None] ^ links[None]
    episode = choice == risky[..., 0, None]
    relation = choice == risky[..., 1, None]
    hit = episode @ law[:, :, 1].T + relation @ law[:, :, 0].T
    return 0.5 + 0.375 * hit
