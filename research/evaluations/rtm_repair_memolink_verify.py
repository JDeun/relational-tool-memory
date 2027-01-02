"""R7610. Independently fit and check a gate on observed record-to-query links."""

from ast import literal_eval

import numpy as np
from rtm_repair_apimemo_verify import _check

_NORMAL = np.repeat(np.eye(32, dtype=bool)[..., None], 2, axis=2)
_TOL = 1e-12


def _signature(args, result):
    call = literal_eval(str(args))
    if type(call) is not tuple:
        raise ValueError("Expected a tuple of arguments")
    return tuple(map(type, call)), type(literal_eval(str(result)))


def features(d):
    x = np.asarray(d["testPhi"], dtype=np.float64)
    runs = np.asarray(d["runs"])
    if (
        x.ndim != 4
        or x.shape[:3] != (32, 3, 2)
        or not x.shape[-1]
        or runs.shape != (32, 3, 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid candidate features or calls")
    np.testing.assert_allclose(np.linalg.norm(x, axis=-1), 1, atol=_TOL, rtol=0)
    queries = [(_signature(args, a), _signature(args, b)) for args, a, b in runs[:, 2]]
    out = np.empty((32, 32, 2, 7))
    for donor, rule in np.ndindex(32, 2):
        notes = x[donor, :2, rule]
        affinity = notes[0] @ notes[1]
        types = [_signature(row[0], row[rule + 1]) for row in runs[donor, :2]]
        for query in range(32):
            # The only cross features use this donor and this query. Neither
            # the identity match nor the correct answer enters the vector.
            (a, b), (c, dot) = notes @ x[query, 2].T
            top = sorted((max(a, b), max(c, dot)))
            common = max(min(a, c), min(b, dot))
            gap = sorted((abs(a - b), abs(c - dot)))
            match = types[0] == types[1] == queries[query][0] == queries[query][1]
            out[query, donor, rule] = (*top, common, affinity, *gap, match)
    return out


def _ridge(train, test):
    # Each of the two populations contributes half of the objective.
    pos, neg = train[_NORMAL], train[~_NORMAL]
    center = (pos.mean(axis=0) + neg.mean(axis=0)) / 2
    variance = (
        ((pos - center) ** 2).mean(axis=0) + ((neg - center) ** 2).mean(axis=0)
    ) / 2
    scale = np.sqrt(variance)

    def standard(rows):
        return np.divide(
            rows - center, scale, out=np.zeros_like(rows), where=scale > _TOL
        )

    a, b = standard(pos), standard(neg)
    matrix = a.T @ a / (2 * len(a)) + b.T @ b / (2 * len(b)) + 0.01 * np.eye(7)
    rhs = (a.mean(axis=0) - b.mean(axis=0)) / 2
    coeff = np.linalg.solve(matrix, rhs)
    return standard(train) @ coeff, standard(test) @ coeff


def decisions(train, d):
    old, new = features(train), features(d)
    fit, predicted = _ridge(old, new)
    allow = np.empty((*_NORMAL.shape, 5), dtype=bool)
    allow[..., 1] = new[..., 6] == 1
    for j, (scores, values) in enumerate(
        ((fit, predicted), *((old[..., k], new[..., k]) for k in (2, 0, 4)))
    ):
        threshold = sorted(scores[_NORMAL])[3]
        allow[..., (0, 2, 3, 4)[j]] = values >= threshold - _TOL
    return {"allow": allow, "features": new}


def recount(z):
    allowed = z["allow"]
    valid = allowed[_NORMAL].mean(axis=0)
    blocked = ~allowed[~_NORMAL]
    reject = blocked.mean(axis=0)
    same = z["features"][..., 6][~_NORMAL] == 1
    matched = blocked[same].mean(axis=0) if same.any() else np.zeros(5)
    balanced = (valid + reject) / 2
    passed = (
        same.sum() >= 32
        and valid[0] >= 0.95
        and reject[0] >= 0.90
        and matched[0] >= 0.75
        and np.all(balanced[0] - balanced[1:] >= 0.02 - _TOL)
    )
    return {
        "valid": valid,
        "reject": reject,
        "matched": matched,
        "balanced": balanced,
        "passed": np.asarray(passed),
    }


def verify(train, d, q, z, y):
    """Check the five link rules. The question-only identity is checked separately."""
    fresh = decisions(train, d)
    _check({k: z[k] for k in fresh}, fresh)
    scores = recount(fresh)
    _check({k: y[k] for k in scores}, scores)
    return scores


def report():
    import rtm_repair_memoblock_policy as block
    import rtm_repair_memofit_data as test
    import rtm_repair_memolink_policy as p
    import rtm_repair_memosigned_data as train

    io, pins = p.io, p.PINS
    sources = (7581, 7596, 7602, 7608, 7609)
    paths = (train.DEST, test.DEST, block.DEST, p.DEST, p.file(7609, "score"))
    result = verify(
        *(io.load(path, pins[n]) for path, n in zip(paths, sources, strict=True))
    )
    return {
        "run": 7610,
        "registration": p.REG,
        "sources": [pins[n] for n in sources],
        "layout": "Rebuild seven relation features, refit class-balanced ridge on the earlier panel and check all donor and type-matched rates.",
    }, result


if __name__ == "__main__":
    import rtm_repair_memolink_policy as p

    p.io.save(p.file(7610, "verify"), *report())
