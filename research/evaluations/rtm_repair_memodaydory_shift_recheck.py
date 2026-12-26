"""One precommitted setting per tool. Score only its unobserved counterpart."""

import numpy as np

_RESERVED = {"observeSame", "observeOpposite", "observeLearned"}


def _array(value, shape, dtype):
    if (
        not isinstance(value, np.ndarray)
        or value.shape != shape
        or value.dtype != dtype
    ):
        raise ValueError("Unexpected array shape or dtype")


def _tools(layout):
    _array(layout, (8, 4), np.int64)
    if not np.array_equal(np.sort(layout.ravel()), np.arange(32)):
        raise ValueError("Expected each tool, question and language slot once")
    return layout // 4


def plan(layout, g, b, a):
    """Freeze setting selection and both possible branches before observation."""
    tools = _tools(layout)
    for value in (g, b, a):
        _array(value, (8, 8), np.float64)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite estimate")
    if (a < 0).any() or (a > 1).any() or not np.array_equal(a[:, ::2], a[:, 1::2]):
        raise ValueError("Need a common magnitude in [0, 1] for each pair")
    conflicts = ((g > 0) != (b > 0)).reshape(8, 4, 2)
    counts = np.zeros((8, 2), dtype=np.int64)
    np.add.at(counts, tools, conflicts)
    pick = (counts[:, 1] > counts[:, 0]).astype(np.int64)
    branches = (a[:, ::2, None] > 0.5) ^ np.array([False, True])
    return {"pick": pick, "counts": counts, "branches": branches}


def evaluate(layout, policy, truth, arms):
    """Resolve a branch per pair, using only that pair's observed setting bit."""
    tools = _tools(layout)
    _array(truth, (8, 8), np.bool_)
    if not isinstance(policy, dict) or policy.keys() != {"pick", "counts", "branches"}:
        raise ValueError("Missing or unexpected policy field")
    pick, counts, branches = (policy[k] for k in ("pick", "counts", "branches"))
    _array(pick, (8,), np.int64)
    _array(counts, (8, 2), np.int64)
    _array(branches, (8, 4, 2), np.bool_)
    if (
        (counts < 0).any()
        or (counts > 4).any()
        or not np.array_equal(pick, counts.argmax(axis=1))
        or (branches[:, :, 0] == branches[:, :, 1]).any()
    ):
        raise ValueError("Invalid precommitted policy")
    if not isinstance(arms, dict) or _RESERVED.intersection(arms):
        raise ValueError("Expected named forecasts without reserved names")
    row, pair = np.indices(tools.shape)
    selected = 2 * pair + pick[tools]
    other = selected ^ 1
    seen = truth[row, selected]
    forecasts = {
        "observeSame": seen,
        "observeOpposite": ~seen,
        "observeLearned": branches[row, pair, seen.astype(np.int64)],
    }
    for key, bits in arms.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Expected a nonempty arm name")
        _array(bits, (8, 8), np.bool_)
        forecasts[key] = bits[row, other]
    target = truth[row, other]
    scores = {}
    for name, pred in forecasts.items():
        hits = pred == target
        by_tool = np.bincount(tools[hits], minlength=8)
        scores[name] = {"hits": int(hits.sum()), "byTool": by_tool.tolist()}
    return {"rows": 32, "arms": scores}
