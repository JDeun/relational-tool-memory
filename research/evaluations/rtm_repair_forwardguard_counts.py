"""R7386. Independent correction decisions and expected credit for forward queries."""

from itertools import product

import numpy as np

_ENV = tuple(product((5, 10, 14, 19), (1, 4, 7)))


def _paths(p, e):
    # The archive and probe have denominators 60 and 20. Retain integer
    # frequencies as the joint histogram grows from zero to fifteen peers.
    w = 20 - p
    reverse = w * (20 - e)
    wrong = 3 * p * e
    rates = (3 * p * (20 - e) + w * e, wrong + reverse, 40 * w)
    table = {(0, 0): 1}
    for _ in range(15):
        new = {}
        for (both, split), count in table.items():
            keys = ((both, split), (both + 1, split), (both, split + 1))
            for key, rate in zip(keys, rates, strict=True):
                new[key] = new.get(key, 0) + count * rate
        table = new
    return table, reverse - wrong


def _rules(threshold):
    paths = [_paths(p, e) for p, e in _ENV]
    allow = []
    risk = []
    for b in range(16):
        for s in range(16 - b):
            denominator = 1200 * sum(table[b, s] for table, _ in paths)
            numerator = sum(table[b, s] * gain for table, gain in paths)
            advantage = numerator / denominator
            allow.append((advantage > 1e-12, advantage > threshold + 1e-12))
    for table, _ in paths:
        selected = [0, 0]
        for key, decisions in zip(sorted(table), allow, strict=True):
            for j, edit in enumerate(decisions):
                if edit:
                    selected[j] += table[key]
        risk.append([count / 1200**15 for count in selected])
    return np.array(allow), np.array(risk)


def _branches(truth, raw):
    """Compare fixed correction and aligning both signs for each realized check."""
    for world, damage, bit in np.ndindex(2, 4, 2):
        receipt = damage ^ world
        observed = world ^ bit
        fixed = receipt if receipt < 2 else observed
        votes = np.stack(
            (
                raw[:, receipt, observed, :, 0],
                raw[:, receipt, observed, :, 3],
                raw[:, receipt, observed, :, 5],
                raw[:, fixed, observed, :, 3],
                raw[:, observed, observed, :, 3],
                raw[:, fixed, fixed, :, 251],
                raw[:, observed, observed, :, 251],
            ),
            axis=-1,
        )
        yield damage, bit, np.where(votes == 0, 0.5, votes == truth[world, :, None])


def recount(index, truth, raw, threshold):
    """Integrate receipt errors and probe reversals exactly across both worlds."""
    index, truth, raw = map(np.asarray, (index, truth, raw))
    if (
        index.ndim != 2
        or index.shape[0] != 128
        or index.shape[1] < 1
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index[:, 0]), np.repeat(np.arange(8), 16))
        or truth.shape != (2, 128)
        or not np.isin(truth, (-1, 1)).all()
        or raw.shape != (2, 4, 2, 128, 252)
        or not np.isin(raw, (-1, 0, 1)).all()
        or np.ndim(threshold) != 0
        or not 0 <= threshold <= 0.25
    ):
        raise ValueError("Invalid paired-world panel or risk threshold")

    allow, risk = _rules(float(threshold))
    p, e = np.array(_ENV).T / 20
    w = (1 - p) / 3
    weights = np.stack((p, w, w, w))
    scores = np.zeros((2, 12, 128, 7))
    for damage, bit, credit in _branches(truth, raw):
        weight = weights[damage] * (e if bit else 1 - e) / 2
        scores += credit[:, None] * weight[None, :, None, None]

    # The fixed and probe-first actions differ only on double disagreement.
    # Select between them with the probability derived from the other slots.
    def combine(j):
        keep = scores[..., j : j + 1]
        return keep + (scores[..., j + 1 : j + 2] - keep) * risk[None, :, None, :]

    methods = np.concatenate((scores[..., :4], combine(3), combine(5)), axis=-1)
    groups = np.stack(
        [methods[:, :, index[:, 0] == g].mean(2) for g in range(8)], axis=2
    )
    fixed = p + 2 * w * (1 - e)
    probe = 1 - e
    return {
        "groups": groups,
        "bound": fixed + risk[:, 0] * (probe - fixed),
        "known": np.maximum(probe, fixed),
        "solo": np.asarray(max(probe.mean(), fixed.mean())),
        "allow": allow,
        "risk": risk,
    }
