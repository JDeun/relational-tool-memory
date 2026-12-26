"""Causal duration belief updates from earlier selected verification replies."""

import numpy as np

from research.runtime.rtm_duration_stream import replay


def select(values, left):
    if (
        values.ndim < 2
        or values.shape[0] != 2
        or values.shape[-1] % 2
        or not ((values >= 0) & (values <= 1)).all()
    ):
        raise ValueError("Expected paired long and short probabilities")
    gap = abs(values[0] - values[1])
    a, b = gap[..., ::2], gap[..., 1::2]
    return (a > b) | ((a == b) & left)


def gather(z, pick):
    if z.shape[-1] != 2 * pick.shape[-1] or pick.dtype != bool:
        raise ValueError("Invalid selection mask")
    return np.where(pick, z[..., ::2], z[..., 1::2])


def checked(probabilities, answers):
    if probabilities.shape != (2, *answers.shape) or not (
        ((probabilities >= 0) & (probabilities <= 1)).all()
        and np.isin(answers, (0, 1)).all()
    ):
        raise ValueError("Expected selected probabilities and binary replies")
    p = probabilities.clip(1e-12, 1 - 1e-12)
    # Use the same precision for both outcomes in the two update formulas.
    likelihood = np.where(answers == 1, p, 1 - p)
    evidence = np.log(likelihood[1]) - np.log(likelihood[0])
    weights, _ = replay(evidence)
    return p, weights
