"""R7514. Reconstruct paired interventions from the four original readouts."""

import numpy as np

_SHAPE = (2, 32, 2, 2, 2, 2, 6)


def decisions(raw):
    """Select only function requests and subtract the neutral paired margin."""
    if len(raw) != 2:
        raise ValueError("Expected both backbones")
    margin = np.empty(_SHAPE, dtype=np.float64)
    for model, capture in enumerate(raw):
        x = np.asarray(capture["logits"])
        if (
            x.shape != (13, 2, 1024, 2)
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
        ):
            raise ValueError("Malformed branch logits")
        logits = x[[0, 1, 11, 12]].astype(np.float64)
        for item, lang, mapping, slip in np.ndindex(32, 2, 2, 2):
            # The requested alias equals the function alias in both displays.
            row = item * 32 + lang * 16 + mapping * (8 + 4) + slip * 2
            first = logits[:, :, row, 0] - logits[:, :, row, 1]
            reverse = logits[:, :, row + 1, 0] - logits[:, :, row + 1, 1]
            off, joint, individual, relation = first - reverse
            j, e, r = joint - off, individual - off, relation - off
            margin[model, item, lang, mapping, slip] = np.column_stack(
                (j, e + r, e, r, (j + e + r) / 2, e / 2 + r)
            )
    votes = np.zeros(margin.shape, dtype=np.int8)
    votes[margin > 1e-12] = 1
    votes[margin < -1e-12] = -1
    return {"margin": margin, "votes": votes}


def _tail(contrast):
    """Count all 65536 sign assignments, including zeros and both endpoints."""
    distribution = np.ones(1, dtype=np.int64)
    for difference in contrast:
        step = 2 * abs(int(difference))
        distribution = np.pad(distribution, (step, 0)) + np.pad(distribution, (0, step))
    distance = abs(np.arange(len(distribution)) - len(distribution) // 2)
    return distribution[distance >= abs(contrast.sum())].sum()


def _adjusted(points):
    by_style = points[:, :16] + points[:, 16:]
    delta = by_style[..., :1] - by_style[..., 1:4]
    counts = np.apply_along_axis(_tail, 1, delta)
    adjusted = np.empty_like(counts, dtype=float)
    for idx, count in np.ndenumerate(counts):
        largest = max(
            c * np.count_nonzero(counts >= c) for c in counts.flat if c <= count
        )
        adjusted[idx] = min(1.0, largest / 65536)
    return adjusted


def recount(z):
    votes = np.asarray(z["votes"])
    margin = np.asarray(z["margin"])
    if (
        votes.shape != _SHAPE
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
        or margin.shape != _SHAPE
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Invalid intervention decisions")
    # A tie earns one half-point. For world 1 the second option is correct.
    points = (1 + votes[..., 0, :]) + (1 - votes[..., 1, :])
    items = points.sum((3, 4))
    lang = items.sum(1)
    total = lang.sum(1)
    adjusted = _adjusted(items.sum(2))
    lead = total[:, :1] - total[:, 1:4]
    valid = (
        (100 * lead >= 2 * 1024)
        & (lang[..., :1] > lang[..., 1:4]).all(1)
        & (adjusted <= 0.05)
    ).all(1)

    choices = votes.reshape(2, 512, 6)
    disagreement = abs(choices[..., 0] - choices[..., 1])
    near = (abs(margin.reshape(2, 512, 6)[..., :2]) <= 1e-4).any(2)
    return {
        "accuracy": total / 1024,
        "language": lang / 512,
        "different": np.count_nonzero(disagreement, axis=1),
        "small": np.count_nonzero((disagreement != 0) & near, axis=1),
        "distance": disagreement.mean(1) / 2,
        "opposed": np.count_nonzero(choices[..., 2] * choices[..., 3] < 0, axis=1),
        "adjusted": adjusted,
        "valid": valid,
    }


def verify(raw, z, y):
    rebuilt = decisions(raw)
    result = recount(rebuilt)
    for saved, expected in ((z, rebuilt), (y, result)):
        for key, value in expected.items():
            actual = np.asarray(saved[key])
            if actual.shape != value.shape or not np.isfinite(actual).all():
                raise ValueError(f"Malformed {key}")
            if value.dtype.kind == "f":
                np.testing.assert_allclose(actual, value, rtol=0, atol=1e-12)
            else:
                np.testing.assert_array_equal(actual, value)
    return result


def report():
    import rtm_repair_memojoint_policy as p

    raw = [
        p.io.load(p.src.file(n, name), p.PINS[n])
        for n, name in enumerate(p.src.MODELS, 7504)
    ]
    z = p.io.load(p.file(7512, "policy"), p.PINS[7512])
    y = p.io.load(p.file(7513, "score"), p.PINS[7513])
    return {
        "run": 7514,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7504, 7505, 7512, 7513)],
        "layout": "Rebuild all paired margins and choices from four original readouts. Verify discrepancies, opposing components, language gates and six exact Holm-adjusted tests.",
    }, verify(raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memojoint_policy as policy

    policy.io.save(policy.file(7514, "verify"), *report())
