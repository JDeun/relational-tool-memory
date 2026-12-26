"""R8382. Integrate all frozen actions over the public delivery-profile law."""

from itertools import product

import numpy as np


def _worlds(a, h):
    """Integer weights for each fork, history, probe, reply, target and day."""
    n = len(h)
    rows = np.arange(n)
    joint = np.zeros((4, n, 2, 4, 6, 4), dtype=np.int64)
    independent = np.zeros(joint.shape[1:], dtype=np.int64)
    for old, current in product(range(4), repeat=2):
        # Relative history likelihoods in units of (1/12)^8. Within a
        # stable fork there is one current provider, within a switch three.
        exception = a[:, old] != h
        likelihood = np.where(exception, 1, 9).prod(1)
        weight = likelihood * (3 if current == old else 1)
        revoked = a[:, current]
        retained = np.where(exception, h, revoked)
        profiles = (revoked, retained)
        targets = [profile[:, 2:, None] == np.arange(4) for profile in profiles]
        # For training, average the target retention coin separately from
        # the receipt coin. The extra factor of two cancels on normalization.
        pooled = weight[:, None, None] * np.add(*targets, dtype=np.int64)
        for keep, profile in enumerate(profiles):
            fork = 2 * int(current != old) + keep
            votes = weight[:, None, None] * targets[keep]
            for item in (0, 1):
                receipt = profile[:, item]
                joint[fork, rows, item, receipt] += votes
                independent[rows, item, receipt] += pooled
    return joint, independent


def _verify_reader(p, counts, arm):
    """Check posterior probabilities and exact top-class ties on reachable paths."""
    prior = counts.sum(2, keepdims=True)
    weights = np.concatenate((prior, counts), axis=2)
    total = weights.sum(-1)
    reachable = total > 0
    possible = weights[reachable]
    probabilities = possible / total[reachable, None]
    for model in p:
        stored = model[..., arm, :][reachable]
        np.testing.assert_allclose(stored, probabilities, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(stored.argmax(-1), possible.argmax(-1))
    # For each possible reply, guess the most likely day separately for
    # each target. Summing before division retains exact ties between probes.
    return counts.max(-1).sum((2, 3)), prior.max(-1).sum((2, 3))


def _expectation(p, joint, probe, normalizer):
    """Condition on each fork, then integrate possible receipts and target days."""
    n = len(probe)
    expected = np.empty((2, 3, n, 4, 11), dtype=np.float64)
    rows = np.arange(n)
    for stage, ask in enumerate((probe, np.zeros_like(probe), None)):
        if ask is None:
            weights = joint[:, :, 0].sum(2, keepdims=True)
            forecast = p[:, :, 0, :1]
        else:
            weights = joint[:, rows, ask]
            forecast = p[:, rows, ask, 1:]
        for model in range(2):
            day = forecast[model].argmax(-1)
            correct = np.take_along_axis(weights, day[None], axis=-1).sum((2, 3))
            # A single fork carries 1/4 of the mass. Each prediction is
            # evaluated against a uniformly sampled one of the six targets.
            expected[model, stage] = (
                correct.swapaxes(0, 1) * 4 / normalizer[:, None, None]
            )
    return expected


def bound(public, policy):
    """Return expected accuracies conditional on public profiles, never actual futures.

    Stages are adaptive, fixed SKU zero, and no receipt. Forks are stable
    revoke, stable retain, switch revoke, switch retain, as in R8381.
    """
    a, h = np.asarray(public["a"]), np.asarray(public["h"])
    probe, p = np.asarray(policy["probe"]), np.asarray(policy["p"])
    n = len(h)
    if (
        n == 0
        or a.shape != (n, 4, 8)
        or h.shape != (n, 8)
        or probe.shape != (n,)
        or p.shape != (2, n, 2, 5, 6, 11, 4)
        or any(x.dtype.kind not in "iu" for x in (a, h, probe))
        or not np.isin(probe, (0, 1)).all()
        or not np.isin(a, np.arange(4)).all()
        or not np.isin(h, np.arange(4)).all()
        or p.dtype.kind != "f"
        or not np.isfinite(p).all()
        or p.min() < 0
    ):
        raise ValueError("Expected public provider profiles and frozen forecast trees")
    np.testing.assert_allclose(p.sum(-1, dtype=float), 1, atol=2e-7, rtol=0)
    joint, training = _worlds(a, h)
    matched = joint.sum(0)
    receipt = matched[:, :, :, 0].sum(-1)
    total = receipt[:, 0].sum(-1)
    np.testing.assert_array_equal(receipt.sum(-1), np.stack((total, total), axis=1))
    np.testing.assert_allclose(
        policy["mass"], receipt / total[:, None, None], atol=1e-12, rtol=0
    )
    normalizer = 6 * total
    train, _ = _verify_reader(p, training, 9)
    train_value = train / (2 * normalizer[:, None])
    np.testing.assert_array_equal(probe, train_value[:, 1] > train_value[:, 0] + 1e-12)
    post, pre = _verify_reader(p, matched, 10)
    values = post / normalizer[:, None]
    before = pre[:, 0] / normalizer
    chosen = values[np.arange(n), probe]
    optimal = values.max(1)
    ceiling = np.array([chosen.mean(), values[:, 0].mean(), before.mean()])
    np.testing.assert_allclose(
        policy["ceiling"], ceiling[[[2, 1], [2, 0]]], atol=1e-12, rtol=0
    )
    by_group = _expectation(p, joint, probe, normalizer)
    group_ceiling = np.stack((chosen, values[:, 0], before))
    accuracy = by_group.mean(3)
    for model in accuracy:
        np.testing.assert_allclose(model[..., 10], group_ceiling, atol=1e-12, rtol=0)
        if np.any(model > group_ceiling[..., None] + 1e-12):
            raise AssertionError("An action exceeds the matched-law information bound")
    expected = accuracy.mean(2)
    return {
        "expectedByGroup": by_group,
        "expected": expected,
        "trainRegret": expected[..., 9:10] - expected[..., :3],
        "probeValues": values,
        "bestProbe": post.argmax(1),
        "bestProbeCeiling": np.asarray(optimal.mean()),
        "probeRegret": np.asarray((optimal - chosen).mean()),
        "headroom": ceiling - expected[0, :, 9],
    }
