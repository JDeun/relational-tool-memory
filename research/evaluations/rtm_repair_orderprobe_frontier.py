"""R6664. Maximize expected action reward under a common literal-loss limit."""

from itertools import pairwise

import numpy as np
import rtm_repair_orderprobe_grid as grid

data = grid.data
io = grid.io
PINS = data.PINS
DEST = data.file(6664, "frontier")


def best(loss, reward, budget):
    x, y = np.asarray(loss, float), np.asarray(reward, float)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or not x.size
        or not np.isfinite([*x, *y, budget]).all()
        or budget < 0
        or x.min() != 0
    ):
        raise ValueError("Expected a feasible zero-loss point")
    hull = []
    for k in np.lexsort((-y, x)):
        if hull and (x[k] == x[hull[-1]] or y[k] <= y[hull[-1]]):
            continue
        while len(hull) > 1:
            a, b = hull[-2:]
            if (y[b] - y[a]) * (x[k] - x[b]) > (y[k] - y[b]) * (x[b] - x[a]):
                break
            hull.pop()
        hull.append(int(k))
    for i, j in pairwise(hull):
        if budget <= x[j]:
            alpha = (budget - x[i]) / (x[j] - x[i])
            return (
                (1 - alpha) * y[i] + alpha * y[j],
                i,
                j,
                alpha,
                (y[j] - y[i]) / (x[j] - x[i]),
            )
    k = hull[-1]
    return y[k], k, k, 0.0, 0.0


def menu(p, adaptive):
    count = p.shape[1] if adaptive else 1
    return np.take(p[:, :count], grid.DIRECT, axis=0).reshape(-1, 2)


def report():
    a = io.load(grid.DEST, PINS[6663])["point"]
    candidate = a[..., grid.MAIN, 0, :]
    limits = np.stack([candidate[..., 1], np.full(candidate.shape[:-1], 0.01)], -1)
    out = np.empty((*limits.shape, 2, 5))
    for idx in np.ndindex(candidate.shape[:-1]):
        for t in range(2):
            points = menu(a[idx], t)
            for k, limit in enumerate(limits[idx]):
                out[(*idx, k, t)] = best(points[:, 1], points[:, 0], limit)
    difference = candidate[..., 0, None, None] - out[..., 0]
    feasible = candidate[..., 1, None] <= limits + 1e-12
    return {
        "run": 6664,
        "registration": grid.REG,
        "sources": [PINS[6663]],
        "layout": "Model, seed, condition, population, loss budget (observed, one percent), menu (fixed gate, all thresholds). Endpoints in direct-major, threshold-minor order. Alpha is weight on second point. Gaps at 1 percent only interpretable for eligible cells.",
    }, {
        "candidate": candidate,
        "limit": limits,
        "eligible": feasible,
        "score": out[..., 0],
        "indices": out[..., 1:3].astype(int),
        "alpha": out[..., 3],
        "price": out[..., 4],
        "gap": difference,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
