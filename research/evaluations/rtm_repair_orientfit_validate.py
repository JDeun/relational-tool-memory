"""R7128. Reconstruct held-out decisions and certify both penalized fits."""

from itertools import combinations

import numpy as np
from rtm_repair_orientfit_check import features, query
from rtm_repair_reliant_audit import _read, _vote


def _table(gram):
    """Gather two positive rows followed by the corresponding two negative rows."""
    pairs = np.array(list(combinations(range(20), 2)))
    support = np.column_stack((2 * pairs, 2 * pairs + 1))
    pool = np.arange(40)
    remaining = np.stack([pool[~np.isin(pool, used)] for used in support])
    evidence = np.empty((8, 190, 12))
    design = np.empty((8, 190, 36, 20))
    for group, channels in enumerate(gram):
        if not np.allclose(channels, channels.swapaxes(-2, -1), rtol=0, atol=1e-12):
            raise ValueError(f"Asymmetric Gram in group {group}")
        rows = channels.transpose(1, 2, 0)
        gg = rows[support[:, :, None], support[:, None, :]].transpose(0, 3, 1, 2)
        cross = rows[remaining[:, :, None], support[:, None, :]].transpose(0, 1, 3, 2)
        evidence[group] = features(gg)
        design[group] = query(gg, cross)
    return evidence, design


def _gradient(design, weights):
    # Rows are already multiplied by their target signs. The mirrored
    # orientation data give exactly the same signed rows and gradient.
    matrix = design.reshape(-1, len(weights))
    margin = matrix @ weights
    tail = np.exp(-np.logaddexp(0.0, margin))
    return 0.005 * weights - (tail @ matrix) / len(matrix)


def _stationarity(train, alpha, beta):
    grads = []
    for table in train:
        evidence, design = _table(table)
        design[:, :, 1::2] *= -1
        grads.append((_gradient(evidence, alpha), _gradient(design, beta)))
    errors = []
    for name, columns in zip(("alpha", "beta"), zip(*grads, strict=True), strict=True):
        gradient = np.mean(columns, axis=0)
        i = int(np.argmax(abs(gradient)))
        error = abs(gradient[i])
        if not np.isfinite(error) or error > 1e-9:
            raise ValueError(
                f"{name} gradient at coefficient {i} is {gradient[i]:.17g}"
            )
        errors.append(error)
    return errors


def _predictions(evidence, design, alpha, beta):
    a, d, k = np.split(evidence, 3, axis=-1)
    c = 4 * a.sum(-1)
    logit = evidence @ alpha
    orient = np.stack([c, d.sum(-1), k.sum(-1), logit], axis=-1)
    confidence = np.where(abs(c) >= 4, 0.9, np.where(c == 0, 0.5, 0.65))
    baseline = np.where(c < 0, 1 - confidence, confidence)
    prob = np.stack([baseline, np.exp(-np.logaddexp(0.0, -logit))], axis=-1)

    x = design[..., :4]
    signs = _vote(x)
    count = signs.sum(-1)
    continuous = x.sum(-1)
    weights = np.maximum(4 * a, 0.0)[:, :, None, :]
    weighted = (weights * signs).sum(-1)
    weak = abs(count) <= 1
    trust = np.divide(
        weighted, weights.sum(-1), out=continuous / 4, where=weighted != 0
    )
    ticket = np.stack(
        [
            count,
            continuous,
            weighted,
            np.where(weak, weighted, count),
            np.where(weak, trust, count / 4),
            design @ beta,
        ],
        axis=-1,
    )
    return orient, ticket, prob


def _votes(summary, name, raw):
    actual = np.asarray(summary[name])
    if actual.shape != raw.shape or actual.dtype != np.int8:
        raise ValueError(f"Invalid {name} vote array")
    expected = _vote(raw)
    mismatch = actual != expected
    if mismatch.any():
        at = tuple(map(int, np.unravel_index(mismatch.argmax(), mismatch.shape)))
        raise ValueError(
            f"{name}{at}: stored {actual[at]}, expected {expected[at]}, raw {raw[at]:.17g}"
        )


def _metric(summary, name, expected):
    stored = _read(summary, name, expected.shape)
    diff = abs(stored - expected)
    error = diff.max()
    if not np.isfinite(error) or error > 1e-8:
        at = tuple(map(int, np.unravel_index(diff.argmax(), diff.shape)))
        raise ValueError(
            f"{name}{at}: stored {stored[at]:.17g}, expected {expected[at]:.17g}"
        )
    return error


def validate(fit, summary):
    """Return max errors in evidence, x, probabilities, alpha and beta gradients."""
    alpha = _read(fit, "alpha", (12,))
    beta = _read(fit, "beta", (20,))
    train = _read(fit, "gram", (2, 8, 4, 40, 40))
    evidence, design = _table(_read(summary, "gram", (8, 4, 40, 40)))
    orient, ticket, prob = _predictions(evidence, design, alpha, beta)
    _votes(summary, "orient", orient)
    _votes(summary, "ticket", ticket)
    errors = [
        _metric(summary, "evidence", evidence),
        _metric(summary, "x", design[..., :4]),
        _metric(summary, "prob", prob),
    ]
    return np.asarray([*errors, *_stationarity(train, alpha, beta)], dtype=np.float64)
