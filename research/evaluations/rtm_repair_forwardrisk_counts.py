"""R7389. Independent peer law, expected credits, and LP optimality checks."""

import numpy as np

_EPS = 1e-9


def _law(env):
    """Extend the conflict and split histogram one peer at a time."""
    env = np.asarray(env, dtype=float)
    if (
        env.ndim != 2
        or env.shape[1] != 3
        or not len(env)
        or not ((env >= 0) & (env <= 1)).all()
        or (env[:, :2].sum(1) > 1 + 1e-12).any()
    ):
        raise ValueError("Invalid history and probe probabilities")
    p, b, e = env.T
    split = np.maximum(0, 1 - p - b)
    agree = p * (1 - e) + b * e
    conflict = p * e + b * (1 - e)
    table = np.ones((len(p), 1, 1))
    for n in range(1, 16):
        new = np.zeros((len(p), n + 1, n + 1))
        new[:, :-1, :-1] += agree[:, None, None] * table
        new[:, 1:, :-1] += conflict[:, None, None] * table
        new[:, :-1, 1:] += split[:, None, None] * table
        table = new
    law = np.concatenate([table[:, j, : 16 - j] for j in range(16)], axis=1)
    return law, p, b, e, split


def certificate(env, x, y):
    """Return the absolute gap after checking both sides of the linear program."""
    law, p, b, e, _ = _law(env)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(p)
    if (
        n < 12
        or x.shape != (136,)
        or y.shape != (n + 136,)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid primal or dual dimensions or coefficients")
    gain = (b * (1 - e) - p * e)[:, None] * law
    goal = gain[:12].mean(0)
    if (x < -_EPS).any() or (x > 1 + _EPS).any() or (gain @ x < -0.005 - _EPS).any():
        raise ValueError("Infeasible correction probabilities")
    risk, cap = y[:n], y[n:]
    if (y < -_EPS).any() or (cap - risk @ gain < goal - _EPS).any():
        raise ValueError("Infeasible dual weights")
    gap = abs(0.005 * risk.sum() + cap.sum() - goal @ x)
    if not np.isfinite(gap) or gap > _EPS:
        raise ValueError("Primal and dual values disagree")
    return float(gap)


def independent(index, truth, raw, env, policy):
    """Reintegrate both latent rules and randomized choices using archived votes."""
    law, p, b, e, split = _law(env)
    index, truth, raw = map(np.asarray, (index, truth, raw))
    policy = np.asarray(policy, dtype=float)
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
        or policy.shape != (136, 4)
        or not ((policy >= -_EPS) & (policy <= 1 + _EPS)).all()
    ):
        raise ValueError("Invalid panel or correction policy")
    apply = law @ policy
    history = (p, b, split / 2, split / 2)
    result = np.zeros((2, len(p), 8, 10))
    for world, damage, reversed_bit in np.ndindex(2, 4, 2):
        initial = damage ^ world
        check = world ^ reversed_bit
        fixed = initial if initial < 2 else check
        votes = np.stack(
            (
                raw[:, initial, check, :, 0],
                raw[:, fixed, check, :, 3],
                raw[:, check, check, :, 3],
                raw[:, fixed, fixed, :, 251],
                raw[:, check, check, :, 251],
            ),
            axis=-1,
        )
        credit = np.where(votes == 0, 0.5, votes == truth[world, :, None])
        by_tool = np.stack(
            [credit[:, index[:, 0] == g].mean(1) for g in range(8)], axis=1
        )
        weight = history[damage] * (e if reversed_bit else 1 - e) / 2
        branch = weight[None, :, None, None] * by_tool[:, None]
        result[..., :2] += branch[..., :2]
        # Fixed and probe-aligned states differ only under double disagreement.
        for start, j in ((2, 1), (6, 3)):
            base = branch[..., j : j + 1]
            delta = branch[..., j + 1 : j + 2] - base
            result[..., start : start + 4] += base + apply[None, :, None, :] * delta
    return result
