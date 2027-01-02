"""R7496. Independently enumerate all eight audit flags using integer masses."""

from itertools import product

import numpy as np

# One unit is 1/20. Keep integer half-credit totals until all uncertainty is pooled.
_RATES = ((1, 7), (2, 5), (4, 4), (5, 2), (7, 1))
_LAYOUT = (32, 2, 2, 2, 2, 2)


def _votes(x, shape):
    if x.shape != shape or x.dtype.kind != "i" or not np.isin(x, (-1, 0, 1)).all():
        raise ValueError("Unexpected signed decisions")


def decisions(d, y):
    """Read each observed history under its own corruption bit, keeping the true world fixed."""
    paths = np.asarray(y["paths"])
    _votes(paths, (2, *_LAYOUT, 16))
    phi = np.asarray(d["testPhi"], dtype=np.float64)
    if (
        phi.ndim != 4
        or phi.shape[:3] != (32, 3, 2)
        or not phi.shape[3]
        or not np.isfinite(phi).all()
    ):
        raise ValueError("Invalid structural feature table")
    votes = np.empty((3, *_LAYOUT, 2, 2, 3), dtype=np.int8)
    for w, a, b in np.ndindex(2, 2, 2):
        out = votes[..., w, a, b, :]
        joint = {(0, 0): 0, (1, 0): 8, (0, 1): 13, (1, 1): 14}[a, b]
        out[:2, ..., 0] = paths[..., w, joint]
        out[:2, ..., 1] = paths[..., w ^ a, 15]
        out[:2, ..., 2] = paths[..., w ^ b, 9]
        for item, (past, check, options) in enumerate(phi):
            direction = options[0] - options[1]
            left = past[w ^ a] @ direction
            right = check[w ^ b] @ direction
            gaps = np.array([(left + right) / 2, left, right])
            out[2, item] = np.where(abs(gaps) <= 1e-12, 0, np.sign(gaps))
    return votes


def _audit(p, q, reverse):
    """Mass on both, past, check per policy. Each flag has a denominator of 20."""
    counts = np.zeros((6, 3), dtype=np.int64)
    test_p, test_q = (q, p) if reverse else (p, q)
    oracle = 1 if test_p < test_q else 2 if test_q < test_p else 0
    for flags in product((0, 1), repeat=8):
        weight = 1
        for bit, rate in zip(flags, (p, q) * 4, strict=True):
            weight *= rate if bit else 20 - rate
        difference = sum(flags[::2]) - sum(flags[1::2])
        preferred = 1 if difference < 0 else 2 if difference > 0 else 0
        choices = (preferred if abs(difference) >= 2 else 0, preferred, 0, 1, 2, oracle)
        for policy, action in enumerate(choices):
            counts[policy, action] += weight
    if not np.all(counts.sum(1) == 20**8):
        raise ArithmeticError("Lost audit branches")
    return counts


def _switch(gain, unit):
    """Interpolate between opposite-signed integer endpoints, allowing an endpoint zero."""
    roots = np.full(len(gain), -1.0)
    for i, (stable, reversed_) in enumerate(gain):
        if abs(stable - reversed_) <= unit * 1e-12:
            continue
        if min(stable, reversed_) <= 0 <= max(stable, reversed_):
            roots[i] = abs(stable) / (abs(stable) + abs(reversed_))
    return roots


def _summary(totals):
    # Each held-out set has 28 items, 16 requests each, and two half-points per request.
    unit = 28 * 16 * 2 * 20**10
    panel = totals.sum(-1)
    across = panel.sum(2)
    gain = across[..., 0] - across[..., 2]
    gap = panel[..., 0] - panel[..., 2]
    extreme = gap[..., 0] + gap[..., -1]
    stable = totals[:, 0].sum(1)
    worst_fold = (stable[:, 0] - stable[:, 2]).min(1)
    # The denominators are divisible by 100. Compare integer totals to avoid
    # rounding a true one-point improvement or a tie across the decision boundary.
    valid = (
        (gain[:, 0] >= (40 * unit) // 100)
        & (across[:, 0, 0] > np.maximum(across[:, 0, 3], across[:, 0, 4]))
        & (worst_fold > 0)
    )
    return {
        "expected": panel / (8 * unit),
        "folds": totals / unit,
        "means": across / (40 * unit),
        "transferGain": gain / (40 * unit),
        "worst": gap[:, 1].min(1) / (8 * unit),
        "strong": extreme / (16 * unit),
        "switch": _switch(gain, 40 * unit),
        "switchStrong": _switch(extreme, 16 * unit),
        "omitMin": worst_fold / (5 * unit),
        "valid": valid,
        "prediction": (extreme[:, 0] >= (16 * unit) // 100) & (extreme[:, 1] < 0),
    }


def recount(votes):
    """Integrate test errors independently of the audit and omit four audited items."""
    _votes(votes, (3, *_LAYOUT, 2, 2, 3))
    earned = np.zeros((3, 32, 2, 2, 3), dtype=np.int64)
    for lang, alias, slip, world in np.ndindex(2, 2, 2, 2):
        # Alias of the requested source equals the alias of the function.
        chosen = votes[:, :, lang, alias, alias, slip, world]
        earned += np.where(chosen == 0, 1, 2 * (chosen == 1 - 2 * world))
    totals = np.empty((3, 2, 5, 6, 8), dtype=np.int64)
    selection = np.empty((5, 2, 3))
    for env, (p, q) in enumerate(_RATES):
        for reverse in (0, 1):
            allocation = _audit(p, q, reverse)
            if not reverse:
                selection[env] = allocation[:2] / 20**8
            r, s = (q, p) if reverse else (p, q)
            per_item = np.zeros((3, 32, 3), dtype=np.int64)
            for a, b in np.ndindex(2, 2):
                weight = (r if a else 20 - r) * (s if b else 20 - s)
                per_item += weight * earned[:, :, a, b]
            for group in range(8):
                target = per_item[:, np.arange(32) % 8 != group].sum(1)
                totals[:, reverse, env, :, group] = target @ allocation.T
    return {**_summary(totals), "selection": selection}


def verify(d, y, z, v):
    votes = decisions(d, y)
    _votes(z["votes"], votes.shape)
    np.testing.assert_array_equal(z["votes"], votes)
    result = recount(votes)
    for key, value in result.items():
        if v[key].shape != value.shape or not np.isfinite(v[key]).all():
            raise ValueError(f"Invalid {key}")
        if value.dtype.kind == "b":
            np.testing.assert_array_equal(v[key], value, strict=True)
        else:
            np.testing.assert_allclose(v[key], value, rtol=0, atol=1e-12)
    return result


def report():
    import rtm_repair_memopos_data as src
    from rtm_repair_memoprior_policy import PINS, REG, file, io

    d = io.load(src.file(7488, "data"), PINS[7488])
    y = io.load(src.file(7491, "policy"), PINS[7491])
    z = io.load(file(7494, "policy"), PINS[7494])
    v = io.load(file(7495, "score"), PINS[7495])
    return {
        "run": 7496,
        "registration": REG,
        "sources": [PINS[i] for i in (7488, 7491, 7494, 7495)],
        "layout": "Rebuild signed actions and enumerate 256 audit patterns per environment. Check both transfers on 28 untouched pairs per fold, selection probabilities, gains, switches and gates using integer totals.",
    }, verify(d, y, z, v)


if __name__ == "__main__":
    import rtm_repair_memoprior_policy as policy

    policy.io.save(policy.file(7496, "verify"), *report())
