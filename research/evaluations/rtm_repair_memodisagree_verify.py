"""R7640. Reconstruct per-tool agreement and recount conditional parity accuracy."""

import numpy as np
from rtm_repair_apimemo_verify import _check


def _signs(phi):
    x = np.asarray(phi, dtype=np.float64)
    if (
        x.ndim != 5
        or x.shape[:4] != (32, 2, 2, 2)
        or not x.shape[-1]
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid two-tool feature panel")
    # Evaluate each history separately against its two potential answers.
    scores = x[:, :, 0] @ x[:, :, 1].swapaxes(-1, -2)
    gap = scores[..., 0] - scores[..., 1]
    return np.where(gap > 1e-12, 1, np.where(gap < -1e-12, -1, 0))


def _observe(d):
    old, new = (_signs(d[name]) for name in ("oldPhi", "testPhi"))
    route = np.empty((32, 4), bool)
    direct = np.empty((32, 4), np.int64)
    double = np.empty((32, 4), bool)
    for i, left, right in np.ndindex(32, 2, 2):
        world = 2 * left + right
        a, b = old[i, 0, left], old[i, 1, right]
        c, e = new[i, 0, left], new[i, 1, right]
        route[i, world] = not (a == c != 0 and b == e != 0)
        double[i, world] = a * c == -1 and b * e == -1
        # Both the prediction and target flip when exactly one candidate
        # list is swapped. The direct branch has the same credit on all
        # eight displays, even if the *product* of the gaps is tiny.
        direct[i, world] = 8 + 8 * a * b * (1 if left == right else -1)
    return route, direct, double


def recount(d, x):
    route, direct, double = _observe(d)
    vote = np.asarray(x["vote"])
    if (
        vote.shape != (2, 32, 8, 4, 14)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Expected signed four-world choices")
    # Sum twice-credit in each item and world, retaining the frozen
    # direct controls even when the unthresholded gap product is tied.
    display = np.asarray([1, -1, -1, 1] * 2, np.int64)
    truth = np.asarray([1, -1, -1, 1], np.int64)
    points = 8 + np.einsum("c,w,micwk->miwk", display, truth, vote)
    scores = points[..., [0, 5, 4, 0, 3, 2, 1]]
    for method in (0, 4, 5, 6):
        scores[..., method] = np.where(route, scores[..., method], direct)
    usage = route.mean()

    def average(rows):
        selected = scores[:, rows].sum(axis=1)
        mean = selected / (16 * max(1, int(rows.sum())))
        # The random control uses the population rate in both strata.
        random = usage * mean[:, 3] + (1 - usage) * mean[:, 1]
        return np.column_stack((mean, random))

    return {"route": route}, {
        "expected": average(np.ones_like(route)),
        "usage": np.array(usage),
        "conditional": np.stack([average(~route), average(route)], axis=1),
        "double": np.array(double.mean()),
    }


def verify(d, x, z, y):
    decisions, metrics = recount(d, x)
    _check({"route": z["route"]}, decisions)
    _check({key: y[key] for key in metrics}, metrics)
    return metrics


def report():
    import rtm_repair_memodisagree_policy as p
    import rtm_repair_memojoin_data as src

    sources = (7623, 7626, 7638, 7639)
    names = (src.DEST, src.file(7626, "policy"), p.DEST, p.file(7639, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for n, path in zip(sources, names, strict=True))
    )
    return {
        "run": 7640,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild per-side signs before combining the two votes. Count display-balanced credit and compare population and conditional accuracies, routing and double reversals.",
    }, result


if __name__ == "__main__":
    import rtm_repair_memodisagree_policy as p

    p.io.save(p.file(7640, "verify"), *report())
