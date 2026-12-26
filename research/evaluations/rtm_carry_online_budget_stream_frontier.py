"""R5366. Upper bound for choosing a use rate on each side of the evidence threshold."""

import hashlib
import json
from itertools import combinations

import numpy as np
import rtm_carry_online_budget_stream_timing as timing

REG = "b76f403f12a1e4e751c31988f515809fed15c3f3"


def affine(z):
    a, b, c, d = z.T
    np.testing.assert_allclose(a + d, b + c, atol=1e-12, rtol=0)
    return a, np.column_stack([b - a, c - a])


def certify(overall, guards):
    # Maximize intercept + c @ point subject to A @ point <= limits.
    intercept, direction = affine(overall)
    base, change = affine(guards)
    scale = max(1e-14, float(abs(guards).max()), float(abs(overall).max()))
    c = direction.mean(0) / scale
    offset = float(intercept.mean()) / scale
    A = np.vstack([-change / scale, np.eye(2), -np.eye(2)])
    limits = np.r_[base / scale, 1.0, 1.0, 0.0, 0.0]
    vertices = []
    upper = np.inf
    for j, k in combinations(range(len(A)), 2):
        ix = [j, k]
        matrix = A[ix]
        if abs(np.linalg.det(matrix)) < 1e-14:
            continue
        x = np.linalg.solve(matrix, limits[ix])
        if (A @ x <= limits + 1e-11).all():
            vertices.append(x.clip(0, 1))
        # Nonnegative combination, bounding the residual independently on [0,1]^2.
        w = np.linalg.solve(matrix.T, c)
        if (w >= -1e-12).all():
            w = w.clip(0)
            bound = offset + w @ limits[ix] + np.maximum(c - w @ matrix, 0.0).sum()
            if bound < upper:
                upper = bound
                ids = ix
                weights = w
    if not vertices:
        raise ValueError("Infeasible guards")
    x = max(vertices, key=lambda v: c @ v)
    probs = np.array(
        [(1 - x[0]) * (1 - x[1]), x[0] * (1 - x[1]), (1 - x[0]) * x[1], x[0] * x[1]]
    )
    lower = float((overall @ probs).mean())
    assert abs(lower - upper * scale) < 1e-12
    assert (guards @ probs).min() >= -1e-12
    assert abs(A[ids] @ x - limits[ids])[weights > 1e-10].max(initial=0) < 1e-9
    # Enumerate the endpoints also on the diagonal.
    slope = A.sum(1)
    ends = limits[slope != 0] / slope[slope != 0]
    valid = ends[(slope[:, None] * ends <= limits[:, None] + 1e-11).all(0)]
    if not len(valid):
        raise ValueError("No feasible common rate")
    rate = float(valid[np.argmax(c.sum() * valid)].clip(0, 1))
    common = float((offset + c.sum() * rate) * scale)
    assert common <= lower + 1e-12 and (base + rate * change.sum(1)).min() >= -1e-12
    return {
        "rates": x.tolist(),
        "value": lower,
        "upper": float(upper * scale),
        "ids": ids,
        "weights": weights.tolist(),
        "scale": scale,
        "minimum": float((guards @ probs).min()),
        "commonRate": rate,
        "commonValue": common,
    }


def report(path=timing.SOURCE):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == timing.LOCK
    d = json.loads(raw)
    ids = [d["methods"].index(m) for m in ("odds", "switch", "reverse", "prior")]
    rows = {}
    for group in ([0], [1], [0, 1]):
        avg, guards, labels = [], [], []
        for j in group:
            for key, v in d["gains"].items():
                value = np.array(v)[:, :, j][:, :, ids]
                avg.extend(value[0])
                for w, name in enumerate(d["windows"][1:], 1):
                    guards.extend(value[w])
                    labels.extend(
                        f"{d['arms'][j]}/{key}/{rate}/{name}" for rate in d["rates"]
                    )
        assert len(guards) == len(labels) == 40 * len(group)
        result = certify(np.array(avg), np.array(guards))
        labels += ["x<=1", "y<=1", "x>=0", "y>=0"]
        result["active"] = [labels[i] for i in result["ids"]]
        result["target"] = float(
            np.mean([d["comparison"][d["arms"][j]][2] for j in group])
        )
        result["impossible"] = result["upper"] < result["target"] - 1e-12
        rows["+".join(d["arms"][j] for j in group)] = result
    return {
        "run": 5366,
        "registration": REG,
        "source": timing.LOCK,
        "exploratory": True,
        "results": rows,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
