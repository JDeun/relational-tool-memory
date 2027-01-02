"""R8391. Replay the expected gains and reallocate a quarter of each paired draw."""

import numpy as np
import rtm_repair_memodaycost_policy as p
import rtm_repair_memodaypair_data as base


def _check(stored, key, expected):
    actual = stored[key]
    if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
        raise ValueError(f"Invalid {key} shape or dtype")
    if expected.dtype.kind == "f":
        if not np.isfinite(actual).all():
            raise ValueError(f"Invalid {key} values")
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=key)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=key)


def _priorities(tree, policy):
    forecasts, mass = tree["p"], tree["mass"]
    n = len(mass)
    if (
        not n
        or n % 4
        or mass.shape != (n, 4, 4)
        or forecasts.shape != (2, n, 21, 4, 10, 4)
        or (mass < 0).any()
        or (forecasts < 0).any()
    ):
        raise ValueError("Expected a complete two-probe tree")
    np.testing.assert_allclose(mass.sum(axis=(1, 2)), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(forecasts.sum(-1, dtype=float), 1, atol=2e-7, rtol=0)
    value = np.zeros((2, n, 4, 4))
    uncertainty = np.empty_like(value)
    for column, arm in enumerate((0, 1, 2, 9)):
        for first in range(4):
            one = forecasts[:, :, 1 + first, :, arm, :].astype(float)
            prediction = one.argmax(-1)
            uncertainty[:, :, first, column] = 1 - one.max(-1).mean(-1)
            law = mass[:, first]
            normalizer = law.sum(-1)
            for second in range(4):
                both = forecasts[:, :, 5 + 4 * first + second, :, arm, :].astype(float)
                # Re-evaluate the frozen first decision under each second forecast.
                fixed = (both * (prediction[..., None] == np.arange(4))).sum(-1)
                regret = (both - fixed[..., None]).max(-1).mean(-1)
                prob = law[:, second] / np.where(normalizer > 0, normalizer, 1)
                value[:, :, first, column] += regret * prob
    _check(policy, "value", value)
    _check(policy, "uncertainty", uncertainty)
    offset = np.arange(n) % 4
    np.random.default_rng(838901).shuffle(offset)
    fork = np.stack([(offset + step) % 4 for step in range(4)])
    _check(policy, "fork", fork)
    return value, uncertainty, fork


def _contrast(rates):
    best = rates[..., 4:].max(-1, keepdims=True)
    return rates[..., :1] - np.concatenate((rates[..., 1:4], best), axis=-1)


def _allocation(priority, gain, draws):
    """Partition unique history ranks. Repeated histories have identical gains."""
    n = len(priority)
    k = n // 4
    ranking = np.lexsort((np.arange(n), -priority))
    rank = np.empty(n, dtype=np.int32)
    rank[ranking] = np.arange(n)
    selected = np.partition(rank[draws], k - 1, axis=1)[:, :k]
    return rank < k, gain[ranking][selected].sum(axis=1)


def verify(tree, earned, policy, score):
    value, uncertainty, fork = _priorities(tree, policy)
    n = fork.shape[1]
    receipt, by_group = earned["receipt"], earned["byGroup"]
    if (
        receipt.shape != (n, 4, 2)
        or receipt.dtype.kind not in "iu"
        or np.any((receipt < 0) | (receipt >= 4))
        or by_group.shape != (2, 3, n, 4, 10)
        or not np.isfinite(by_group).all()
        or np.any((by_group < 0) | (by_group > 1))
    ):
        raise ValueError("Invalid matched retrieval outcomes")
    rows = np.arange(n)
    draws = np.random.default_rng(838904).integers(n, size=(4096, n)).astype(np.int32)
    assignment = np.full((2, 4, n, 7), 0.25)
    success = np.empty_like(assignment)
    bootstrap = np.zeros((4096, 2, 7))
    readers = [0, 0, 0, 0, 1, 2, 9]
    for panel, future in enumerate(fork):
        first, second = receipt[rows, future].T
        if (tree["mass"][rows, first, second] <= 0).any():
            raise ValueError("Unreachable receipt pair")
        for model in range(2):
            one = by_group[model, 1, rows, future][:, readers]
            both = by_group[model, 0, rows, future][:, readers]
            gain = both - one
            forecast = value[model, rows, first]
            risk = uncertainty[model, rows, first, 0]
            priorities = (
                forecast[:, 0],
                risk,
                -forecast[:, 0],
                None,
                *forecast[:, 1:].T,
            )
            for j, priority in enumerate(priorities):
                if priority is None:
                    addition = 0.25 * gain[:, j][draws].sum(axis=1)
                else:
                    picked, addition = _allocation(priority, gain[:, j], draws)
                    assignment[model, panel, :, j] = picked
                bootstrap[:, model, j] += addition
            success[model, panel] = one + assignment[model, panel] * gain
    # Each history enters every panel with the same multiplicity. Sum its
    # four one-receipt outcomes once, then add the reallocated gains.
    baseline = by_group[:, 1].sum(axis=2)
    for model in range(2):
        for j, reader in enumerate(readers):
            bootstrap[:, model, j] += baseline[model, :, reader][draws].sum(axis=1)
    by_panel = success.mean(axis=2)
    accuracy = by_panel.mean(axis=1)
    delta = _contrast(accuracy)
    interval = np.percentile(
        _contrast(bootstrap / (4 * n)), [2.5, 97.5], axis=0
    ).transpose(1, 2, 0)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    results = {
        "assignment": assignment,
        "success": success,
        "byPanel": by_panel,
        "accuracy": accuracy,
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :3].all(axis=1),
        "internal": passed.all(axis=1),
    }
    for key, expected in results.items():
        _check(score, key, expected)
    results["overlap"] = np.count_nonzero(
        assignment[..., 0] * assignment[..., 1], axis=2
    )
    return results


def report():
    tree, earned = base.read(8386), base.read(8387)
    if len(tree["mass"]) != 1024:
        raise ValueError("R8391 requires 1024 histories")
    counted = verify(tree, earned, p.read(8389), p.read(8390))
    return {
        "run": 8391,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8386, 8387, 8389, 8390)],
        "models": p.MODELS,
        "seeds": [838901, 838904],
        "layout": (
            "Recomputed gain per receipt and reader. Repartitioned ranks within "
            "each paired draw. Overlap counts histories selected by both internal "
            "value and uncertainty per model and panel."
        ),
    }, counted


if __name__ == "__main__":
    p.io.save(p.file(8391, "verify"), *report())
