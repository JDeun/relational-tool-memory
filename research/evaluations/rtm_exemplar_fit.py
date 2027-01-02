"""Within-tool competing allocations of two diagnostics to four descriptions."""

from collections import Counter
from itertools import combinations

import numpy as np
from rtm_context_policy import unit

ARMS = (
    "joint",
    "episode",
    "relation",
    "sham",
    "off",
    "dot",
    "similarity",
    "base",
    "uniform",
    "skip",
)
OTHER = np.stack([np.delete(np.arange(4), j) for j in range(4)])
HYP = np.array(
    [[int(i in pair) for i in range(4)] for pair in combinations(range(4), 2)]
)
SIGN = 2 * HYP - 1
RIDGE = (0.01, 0.1, 1.0)
TEMPERATURE = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
Q = (0.0, 0.25, 0.5)


def chars(notes):
    result = np.zeros((len(notes), 4, 4))
    for t, strings in enumerate(notes):
        counts = []
        for text in strings:
            s = str(text).lower()
            counts.append(Counter(s[k : k + 3] for k in range(len(s) - 2)))
        for i, j in combinations(range(4), 2):
            a, b = counts[i], counts[j]
            d = np.sqrt(sum(z * z for z in a.values()) * sum(z * z for z in b.values()))
            result[t, i, j] = result[t, j, i] = (
                sum(z * b[k] for k, z in a.items()) / d if d else 0.0
            )
    return result


def pair_score(sim):
    out = np.zeros((len(sim), 6))
    for i, j in combinations(range(4), 2):
        out += sim[:, i, j, None] * (HYP[:, i] == HYP[:, j])
    return out


def margin(logits):
    gap = logits[..., 0] - logits[..., 1]
    return (gap[..., 0] - gap[..., 1]) / 2


def features(x, tail):
    # Axes: tool, inspected description, reported message, hypothesis, feature.
    if tail.shape != (40, 4, 2, 3, 2, 5, 2) or not np.isfinite(tail).all():
        raise ValueError("Expected both reports, orders and five valid arms")
    if np.max(abs(tail[..., 4, :] - x["logits"][:, OTHER][:, :, None])) > 0.001:
        raise ValueError("Unmatched no-write replay")

    def centered(u):
        return unit(u - u[:16].mean((0, 1)))

    raw = x["noteH"].astype(float)
    e = centered(raw)
    target = x["mlpInput"].astype(float)
    c = centered(target.mean(2))
    errors = x["errorH"].astype(float)
    contrast = unit(errors[:, 0] - errors[:, 1])
    gap = unit(raw) @ (unit(errors)[:, 0] - unit(errors)[:, 1])[..., None]
    direct = np.stack(
        [
            margin(x["logits"].astype(float)) @ SIGN.T,
            pair_score(chars(x["notes"])),
            pair_score(e @ e.transpose(0, 2, 1)),
            pair_score(c @ c.transpose(0, 2, 1)),
            gap[..., 0] @ SIGN.T,
        ],
        axis=-1,
    )
    direct = np.broadcast_to(direct[:, None, None], (40, 4, 2, 6, 5))

    def dot(v):
        return np.einsum("tifj,hij->tifh", v, SIGN[:, OTHER])

    scores = margin(tail.swapaxes(4, 5))
    shift = scores - scores[..., 4:5]
    changes = [dot(shift[..., a]) for a in range(4)]
    sign = np.array([1.0, -1.0])
    write = unit(e[:, :, None] + contrast[:, None, None, :] * sign[:, None])
    orderdiff = unit(target[:, :, 0] - target[:, :, 1])
    extra = dot(np.einsum("tifd,tijd->tifj", write, orderdiff[:, OTHER]))
    similar = np.einsum("tid,tijd->tij", e, e[:, OTHER])
    similarity = dot(similar[:, :, None, :] * sign[:, None])
    return np.concatenate(
        [direct, np.stack([*changes, extra, similarity], axis=-1)], axis=-1
    )


def select(z, j):
    if j == 7:
        return z[..., :1]
    if j in (4, 9):
        return z[..., :5]
    if j == 8:
        return np.zeros_like(z[..., :1])
    return z[..., [0, 1, 2, 3, 4, 5 + (j if j < 4 else j - 1)]]


def fit(train, y, test, penalty):
    def flatten(u):
        return u.reshape(-1, u.shape[-1])

    x = flatten(train)
    size = np.sqrt(np.mean(x * x, axis=0))
    size = np.where(size > 0, size, 1.0)
    x = x / size
    target = np.broadcast_to(y[:, None, None, :], train.shape[:-1]).ravel() - 1 / 6
    coef = np.linalg.solve(
        x.T @ x + len(x) * penalty * np.eye(x.shape[-1]), x.T @ target
    )
    return (test / size) @ coef, coef, size


def forecasts(logits, q):
    # Only q < 1/2 uses a report at evaluation time. q=1/2 is also used
    # internally to recover the prior from the report-independent direct arm.
    likelihood = np.where(HYP.T[:, None, :] == np.array([1, 0])[:, None], 1 - q, q)
    safe = np.where(likelihood > 0, logits, -np.inf)
    raw = np.exp(safe - safe.max(-1, keepdims=True)) * likelihood
    post = raw / raw.sum(-1, keepdims=True)
    return np.einsum("...ifh,hij->...ifj", post, HYP[:, OTHER])


def train(z, y):
    if y.shape != (16, 4) or y.dtype != bool or not (y.sum(1) == 2).all():
        raise ValueError("Exactly sixteen historical two-two assignments")
    y0 = (y[:, None, :] == HYP).all(-1)
    x = z - z.mean(axis=-2, keepdims=True)
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    errors = np.empty((len(RIDGE), len(TEMPERATURE)))
    for i, ridge in enumerate(RIDGE):
        held = np.empty((16, 4, 2, 6))
        for k in range(16):
            take = np.arange(16) != k
            held[k] = fit(x[:16][take], y0[take], x[k], ridge)[0]
        err = []
        for rate in Q[:2]:
            # All four inspection positions and both possible noisy reports.
            weight = np.where(y[:, :, None] == np.array([1, 0]), 1 - rate, rate)
            predicted = forecasts(
                held[None] * np.array(TEMPERATURE)[:, None, None, None, None], rate
            )
            loss = (predicted - y[:, OTHER][:, :, None]) ** 2
            err.append((loss.mean(-1) * weight).sum(-1).mean((1, 2)))
        errors[i] = np.mean(err, axis=0)
    rid, temp = np.unravel_index(errors.argmin(), errors.shape)
    scores, coef, size = fit(x[:16], y0, x[16:], RIDGE[rid])
    return {
        "score": scores * TEMPERATURE[temp],
        "validation": errors,
        "choice": np.array([RIDGE[rid], TEMPERATURE[temp]]),
        "coef": np.pad(coef, (0, 6 - len(coef))),
        "rms": np.pad(size, (0, 6 - len(size))),
    }


def predict(z, y):
    arms = [train(select(z, j), y) for j in range(9)]
    results = {k: np.stack([a[k] for a in arms]) for k in arms[0]}
    logits = results["score"]
    skip = forecasts(logits[4], 0.5)
    np.testing.assert_array_equal(skip[:, :, 0], skip[:, :, 1])
    paid = np.stack([forecasts(logits, q) for q in Q[:2]], axis=1)
    all_rates = np.concatenate(
        (paid, np.broadcast_to(skip, (9, 1, *skip.shape))), axis=1
    )
    results["prob"] = np.concatenate(
        [all_rates, np.broadcast_to(skip, (1, 3, *skip.shape))]
    )
    return results
