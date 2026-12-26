"""Fit a regularized local linearization through a scalar rank-one write."""

import numpy as np


def augmented(obs, x):
    lang = np.arange(64) % 2
    z = (x.astype(float) - obs["loc"][lang, None]) / obs["sd"][lang, None]
    return np.concatenate((z, np.full((*z.shape[:2], 1), 10.0)), axis=-1)


def design(z):
    flat = z.reshape(-1, z.shape[-1])
    return np.block([[-flat, -flat], [flat, -flat]])


def solve(obs, states, actual, jac):
    features = augmented(obs, states)
    if (
        actual.shape != (2, 64, 4)
        or jac.shape != actual.shape
        or not np.isfinite(jac).all()
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Missing derivative measurements")
    targets = np.stack([-obs["train_sign"], obs["train_sign"]])
    result = []
    for lang in (0, 1):
        x = design(features[lang::2])
        residual = (targets - actual)[:, lang::2].ravel()
        j = x * jac[:, lang::2].reshape((-1, 1))
        step = j.T @ np.linalg.solve(j @ j.T + 102.4 * np.eye(len(j)), residual)
        result.append(step.reshape(2, -1))
    return np.stack(result)


def initial(fb):
    f, b = fb.transpose(2, 0, 1).astype(float)
    return np.stack([-f - b, f - b])


def corrected(obs, states, fb, step):
    features = augmented(obs, states)
    adjust = np.stack([features[i] @ step[i % 2].T for i in range(64)])
    return initial(fb.astype(float) + adjust)
