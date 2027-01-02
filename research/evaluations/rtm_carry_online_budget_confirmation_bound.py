"""R5485. Upper bound a three-coefficient clipped probability forecast on R5264."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_increment as model

cache = model.cache
REG = "fdc84d486912082a42faf7ef9bca6e84405b9025"
LOCK = "8325b82a6ee0e0ebf9a3e780a4bd2e5a05e4e3edcdfafd6fca3b3b6edcdd29ee"
DEST = cache.ROOT / "rtm-autoresearch-5485-confirmation-bound.json"
CORNERS = np.array(list(product([False, True], repeat=3)))
PAD = 1e-10
LIMIT = 512


def prepare(data, labels, arm):
    rows = []
    for j, p, y, w, a, b, c in model.paths(data, labels):
        if j != arm:
            continue
        design = np.stack([a, b, c[0]], axis=-1).reshape(-1, 3)
        prob = np.broadcast_to(p, a.shape).ravel()
        label = np.broadcast_to(y + p, a.shape).ravel()
        np.testing.assert_allclose(label, label.round(), atol=1e-14, rtol=0)
        assert np.isin(label.round(), [0, 1]).all()
        sign = 1 - 2 * label.round()
        # Use t=p when y=0 and t=1-p when y=1. A row holds t0, signed design, mass.
        weight = w.sum(0).ravel() / (4 * 4 * 256 * 64)
        rows.append(
            np.column_stack(
                [np.where(sign > 0, prob, 1 - prob), design * sign[:, None], weight]
            )
        )
    return np.concatenate(rows)


def direct(rows, theta):
    r = rows[:, 0]
    t = r + rows[:, 1:4] @ theta
    return np.array([rows[:, 4] @ (r * r - x * x) for x in (t, np.clip(t, 0, 1))])


class Bound:
    def __init__(self, rows):
        if (
            rows.ndim != 2
            or rows.shape[1] != 5
            or not np.isfinite(rows).all()
            or (rows[:, -1] < 0).any()
        ):
            raise ValueError("Invalid weighted rows")
        t, x, w = rows[:, 0], rows[:, 1:4], rows[:, 4]
        self.gram = (x.T * w) @ x
        self.rhs = -x.T @ (w * t)
        center = t + x @ ((model.LOW + model.HIGH) / 2)
        radius = abs(x) @ ((model.HIGH - model.LOW) / 2)
        use = (center - radius <= 1e-13) | (center + radius >= 1 - 1e-13)
        self.t = t[use]
        self.x = x[use]
        self.w = w[use]
        self.memo = {}
        self.best = -np.inf
        self.theta = None

    def raw(self, theta):
        return theta @ (2 * self.rhs - self.gram @ theta)

    def improvement(self, theta):
        key = tuple(theta)
        if key not in self.memo:
            z = self.t + self.x @ theta
            decrease = z * z - np.clip(z, 0, 1) ** 2
            self.memo[key] = float(self.w @ decrease)
        return self.memo[key]

    def box(self, low, high):
        if (low < model.LOW).any() or (high > model.HIGH).any() or (low >= high).any():
            raise ValueError("Outside registered box")
        scale = (high - low) / (model.HIGH - model.LOW)
        offset = low - scale * model.LOW
        x, _ = model.solve(
            self.gram * scale[:, None] * scale[None, :],
            (self.rhs - self.gram @ offset) * scale,
        )
        point = np.clip(offset + x * scale, low, high)
        grad = 2 * (self.rhs - self.gram @ point)
        base = self.raw(point)
        corners = np.where(CORNERS, high, low)
        cap = -np.inf
        for k, v in enumerate([*corners, point]):
            extra = self.improvement(v)
            value = self.raw(v) + extra
            if value > self.best:
                self.best = float(value)
                self.theta = v.copy()
            if k < 8:
                cap = max(cap, base + grad @ (v - point) + extra)
        return float(cap)


def search(rows, target, limit=LIMIT):
    bound = Bound(rows)
    leaves = {}

    def insert(key, lo, hi):
        leaves[key] = (bound.box(lo, hi), lo, hi)

    insert("", model.LOW, model.HIGH)
    trace = []
    for step in range(limit + 1):
        key = max(leaves, key=lambda k: leaves[k][0])
        cap, lo, hi = leaves[key]
        assert cap + PAD >= bound.best
        if cap + PAD < target or bound.best - PAD > target or step == limit:
            break
        dim = int(np.argmax((hi - lo) * np.sqrt(np.diag(bound.gram))))
        mid = (lo[dim] + hi[dim]) / 2
        trace.append([key, dim, cap, bound.best])
        left = hi.copy()
        right = lo.copy()
        left[dim] = mid
        right[dim] = mid
        del leaves[key]
        insert(key + "0", lo, left)
        insert(key + "1", right, hi)
    volume = sum(np.prod(hi - lo) for _, lo, hi in leaves.values())
    np.testing.assert_allclose(
        volume, np.prod(model.HIGH - model.LOW), atol=1e-12, rtol=0
    )
    pre, post = direct(rows, bound.theta)
    check = max(abs(pre - bound.raw(bound.theta)), abs(post - bound.best))
    assert check < 1e-12
    return {
        "upper": cap + PAD,
        "lower": bound.best - PAD,
        "theta": bound.theta.tolist(),
        "error": float(check),
        "trace": trace,
        "leaves": {k: v[0] for k, v in leaves.items()},
        "cornersAndPoints": len(bound.memo),
        "possibleClipping": len(bound.t),
        "rows": len(rows),
        "verdict": "below"
        if cap + PAD < target
        else "attained"
        if bound.best - PAD > target
        else "open",
    }


def report(root):
    assert sha256(model.DEST.read_bytes()).hexdigest() == LOCK
    old = json.loads(model.DEST.read_text())
    meta, _, _, labs, load = model.side.dataset(root)
    forecasts = np.asarray(old["byPanel"])[:, :, 0]
    coef = np.asarray(old["coef"])[:, :, 0]
    results = []
    for j in range(2):
        panels = []
        checks = []
        for i in range(4):
            rows = np.concatenate([prepare(load(i, t), labs[i], j) for t in range(2)])
            panels.append(rows)
            pre, post = direct(rows, coef[i, j])
            polynomial = Bound(rows)
            checks.append(
                [
                    float(abs(post * 4 - forecasts[i, j])),
                    float(4 * abs(pre - polynomial.raw(coef[i, j]))),
                ]
            )
        assert np.max(checks) < 1e-12
        result = search(np.concatenate(panels), meta["target"])
        result["panelErrors"] = checks
        print(
            j,
            result["lower"] * 1e6,
            result["upper"] * 1e6,
            len(result["trace"]),
            result["verdict"],
            flush=True,
        )
        results.append(result)
    return {
        "run": 5485,
        "registration": REG,
        "source": "R5264 reused with outcomes",
        "prior": LOCK,
        "arms": meta["arms"],
        "results": results,
        "target": meta["target"],
        "pad": PAD,
        "limit": LIMIT,
        "low": model.LOW.tolist(),
        "high": model.HIGH.tolist(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    cache.write(DEST, report(parser.parse_args().root))
