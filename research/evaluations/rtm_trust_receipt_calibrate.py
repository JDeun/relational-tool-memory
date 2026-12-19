"""R1797. Fit monotone attenuation in one pool and apply it to the other."""

import numpy as np
import rtm_trust_receipt_tool_score as source
import torch

tool = source.tool
data = tool.data
PATH = data.root / "rtm-autoresearch-1797-transfer.npz"
LOCK = "d12661ee2b32b816b07b8c6a0d4c21e94a250db8f7835e92af780c357ff3ede4"
METHODS = (*tool.trial.KINDS, "same_mixed", "weight")
NAMES = tuple("cal_" + k for k in METHODS) + ("constant",)
VERTICES = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def solve(x, t):
    """Project onto the triangle of feasible forecasts, preferring its diagonal."""
    candidates = []
    for left, right in zip(VERTICES, np.roll(VERTICES, -1, axis=0), strict=True):
        v = x @ (right - left)
        den = v @ v
        step = np.clip((t - x @ left) @ v / den, 0.0, 1.0) if den else 0.0
        candidates.append(left + step * (right - left))
    ab, _, rank, _ = np.linalg.lstsq(x, t, rcond=None)
    if rank == 2 and 0 <= ab[0] <= ab[1] <= 1:
        candidates.append(ab)

    def cost(pair):
        residual = x @ pair - t
        return residual @ residual

    constant = candidates[0]
    best = min(candidates, key=cost)
    if cost(constant) <= cost(best) + 1e-14:
        best = constant
    assert cost(best) <= min(cost(constant), cost(VERTICES[2])) + 1e-11
    # Each feasible displacement must have a non-negative directional derivative.
    assert (((VERTICES - best) @ x.T) @ (x @ best - t)).min() >= -1e-9
    return best, constant


def components(p):
    a, m = [p[tool.NAMES.index(k)] for k in ("use", "omit")]
    assert a.shape == m.shape and a.shape[0] == 2
    return a, m


def fit(p, y, e):
    a, m = components(p)
    assert a.shape == (2, *y.shape)
    root = np.sqrt([1 - e, e])[:, None, None]
    t = ((y - a) * root).ravel()
    params = []
    fixed = None
    for k in METHODS:
        # P=A+w(M-A), so the two regressors are (1-w)(M-A) and w(M-A).
        raw = p[tool.NAMES.index(k)]
        x = np.stack([((m - raw) * root).ravel(), ((raw - a) * root).ravel()], 1)
        ab, c = solve(x, t)
        if fixed is None:
            fixed = c
        np.testing.assert_allclose(fixed, c, atol=1e-12, rtol=0)
        params.append(ab)
    return np.stack([*params, fixed])


def apply(p, params):
    a, m = components(p)
    assert params.shape == (len(NAMES), 2)
    assert (
        params[:, 0] <= params[:, 1]
    ).all() and 0 <= params.min() <= params.max() <= 1
    assert params[-1, 0] == params[-1, 1]
    output = []
    for k, (alpha, beta) in zip(METHODS, params[:-1], strict=True):
        raw = p[tool.NAMES.index(k)]
        output.append(a + alpha * (m - raw) + beta * (raw - a))
    output.append(a + params[-1, 0] * (m - a))
    q = np.stack(output)
    assert -1e-12 <= q.min() <= q.max() <= 1 + 1e-12
    return q.clip(0.0, 1.0)


def transfer(train, y, test):
    params = np.stack([fit(p, y, e) for p, e in zip(train, tool.RATES, strict=True)])
    return params, np.stack([apply(p, b) for p, b in zip(test, params, strict=True)])


def prepare():
    assert (
        data.seal.sha(tool.PATH) == LOCK and data.seal.sha(data.PATH) == tool.trial.LOCK
    )
    result = {
        "names": np.array(NAMES),
        "source": np.array(LOCK),
        "rates": np.array(tool.RATES),
    }
    with (
        np.load(tool.PATH, allow_pickle=False) as saved,
        np.load(data.PATH, allow_pickle=False) as f,
    ):
        assert tuple(saved["names"]) == tool.NAMES and len(set(f["sources"])) == 2
        np.testing.assert_array_equal(saved["rates"], tool.RATES)
        for train, test in zip(tool.KEYS, tool.KEYS[::-1], strict=True):
            # The application path receives neither target labels nor match or period flags.
            y, _ = source.targets(train, f)
            result[test + "FitOn"] = np.array(train)
            result[test + "Params"], result[test] = transfer(
                saved[train], y, saved[test]
            )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    data.pairs.base.save(prepare(), PATH)
