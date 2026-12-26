"""R7113. Independent NumPy replay of the late signal and all selection rules."""

import numpy as np

_STATES = np.array([(1, 1), (-1, -1), (-1, 1), (1, -1), (0, 1), (1, 0)])
_FACTORS = np.array([1, 4, 16, 64])


def _read(data, key, shape):
    x = np.asarray(data[key])
    if x.shape != shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError(f"Invalid {key}")
    return x.astype(np.float64, copy=False)


def _vote(x):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite vote")
    return (x > 1e-12).astype(np.int8) - (x < -1e-12).astype(np.int8)


def _routes(data):
    route = np.asarray(data["index"])[:, :2]
    h = np.asarray(data["historyIndex"])
    if (
        route.shape != (128, 2)
        or route.dtype.kind not in "iu"
        or not np.isin(route[:, 0], np.arange(8)).all()
        or not np.isin(route[:, 1], (0, 1)).all()
        or h.shape != (64, 4)
        or not np.array_equal(h[:, :2], np.repeat(list(np.ndindex(8, 2)), 4, axis=0))
        or not np.array_equal(h[:, 3], np.tile([0, 1], 32))
    ):
        raise ValueError("Invalid historical arrangement or request route")
    slot = 2 * route[:, 0].astype(int) + route[:, 1].astype(int)
    order = np.asarray(data["order"])
    if (
        order.shape != (128, 4)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order, axis=1), 4 * slot[:, None] + np.arange(4))
    ):
        raise ValueError("Incorrect historical display order")
    labels = _read(data, "receipt", (64,)).reshape(16, 4)
    if not np.isin(labels, (-1, 1)).all() or (labels[:, :2] + labels[:, 2:]).any():
        raise ValueError("Need opposite labels for each stored pair")
    return slot, labels.astype(np.int8)


def _compare(gram, cross, labels):
    """Use full center differences. Last two axes of cross are channel and support."""
    pos, neg = labels == 1, labels == -1
    direction = gram[..., pos].mean(-1) - gram[..., neg].mean(-1)
    a = direction[:, pos].mean(-1)
    b = direction[:, neg].mean(-1)
    # a-b is the squared length of the full direction, four times the
    # registered squared half-direction. a+b corrects for the two centroid norms.
    d = cross[..., pos].mean(-1) - cross[..., neg].mean(-1)
    num = 2 * d - (a + b)
    return np.divide(num, a - b, out=np.zeros_like(num), where=(a - b) > 4e-12).clip(
        -1, 1
    )


def _memory(data, slot, labels):
    gram = _read(data, "gram", (16, 4, 4, 4))
    cross = _read(data, "cross", (128, 4, 4))
    values = np.zeros((6, 128, 4))
    weight = np.zeros((6, 16, 4), dtype=int)
    v = np.arange(4) % 2
    for s, signs in enumerate(_STATES):
        for k, receipt in enumerate(labels):
            assigned = signs[v] * receipt
            rows = slot == k
            values[s, rows] = _compare(gram[k], cross[rows], assigned)
            if not signs.all():
                continue
            for removed in (0, 1):
                held = v == removed
                train = assigned.copy()
                train[held] = 0
                queries = gram[k].transpose(1, 0, 2)[held]
                trial = _compare(gram[k], queries, train)
                weight[s, k] += assigned[held] @ _vote(trial)
    return values, weight.clip(min=0)


def _decide(values, weights):
    signs = _vote(values)
    votes = signs.sum(-1)
    continuous = values.sum(-1)
    weighted = (signs * weights).sum(-1)
    strength = continuous / 4
    used = weighted != 0
    strength[used] = weighted[used] / weights.sum(-1)[used]
    strong = abs(votes) >= 2
    strength[strong] = votes[strong] / 4
    controls = np.stack(
        [
            votes,
            continuous,
            weighted,
            np.where(votes == 0, continuous, votes),
            np.where(votes == 0, weighted, votes),
            np.where(strong, votes, continuous),
            np.where(strong, votes, weighted),
            strength,
        ],
        axis=1,
    )
    return votes, strength, _vote(controls)


def _stages(values, weights, strength, votes, slot):
    # In the local intervention only group two uses the inverted record.
    stages = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 0, 0])
    reads, rates, signals = values[stages], weights[stages], strength[stages]
    for panel in (reads, rates, signals):
        panel[:3] = 0
    signals[4] = votes[0] / 4
    changed = slot // 2 == 2
    reads[11, changed] = values[1, changed]
    signals[11, changed] = strength[1, changed]
    rates[11, 4:6] = weights[1, 4:6]
    return reads, rates, signals


def _normalize(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (np.isfinite(length) & (length > 0)).all():
        raise ValueError("Invalid neutral hidden state")
    return x / length


def _hidden(hidden, order, assigned):
    """Restore canonical row order before matching neutral tags and the question."""
    if hidden.ndim != 4 or hidden.shape[:3] != (128, 2, 5):
        raise ValueError("Missing neutral marker vectors")
    h = _normalize(_normalize(hidden.astype(float)).sum(1))
    canonical = h[np.arange(128)[:, None], np.argsort(order, axis=1)]
    pos = np.where((assigned[:, :2] > 0)[..., None], canonical[:, :2], canonical[:, 2:])
    neg = np.where((assigned[:, :2] < 0)[..., None], canonical[:, :2], canonical[:, 2:])

    def match(a, b):
        diff = a - b
        power = (diff * diff).sum(-1)
        numerator = ((2 * h[:, 4] - a - b) * diff).sum(-1)
        return np.divide(numerator, power, out=np.zeros(128), where=power > 4e-24).clip(
            -1, 1
        )

    pooled = match(pos.mean(1), neg.mean(1))
    single = (match(pos[:, 0], neg[:, 0]) + match(pos[:, 1], neg[:, 1])) / 2
    return np.stack([pooled, single])


def audit(data, raw):
    """Return clean selections, six-state selections and three reconstruction errors."""
    slot, labels = _routes(data)
    values, weights = _memory(data, slot, labels)
    votes, strength, controls = _decide(values, weights[:, slot])
    errors = []
    trace = _stages(values, weights, strength, votes, slot)
    for key, expected in zip(("read", "weight", "strength"), trace, strict=True):
        actual = _read(raw, key, expected.shape)
        error = np.max(abs(expected - actual))
        if error > (0 if key == "weight" else 1e-8) or actual[:3].any():
            raise ValueError(f"Invalid {key} reconstruction: {error}")
        errors.append(error)
    logits = _read(raw, "logits", (13, 128, 2, 2))
    # The second display interchanges the two visible labels.
    margin = (logits[:, :, 0, 0] - logits[:, :, 0, 1]) - (
        logits[:, :, 1, 0] - logits[:, :, 1, 1]
    )
    neutral = _hidden(raw["hidden"], data["order"], labels[slot])
    adjusted = margin[:3, None, :] + _FACTORS[None, :, None] * strength[0]
    clean = np.vstack(
        [
            _vote(margin[:6]),
            _vote(values[0].T),
            controls[0],
            _vote(neutral),
            _vote(adjusted.reshape(12, 128)),
        ]
    )
    damaged = np.concatenate(
        [_vote(margin[5:11])[:, None], controls[:, [0, 1, 6, 7]]], axis=1
    )
    return clean, damaged, np.array(errors)
