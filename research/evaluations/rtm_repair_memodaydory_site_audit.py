"""Audit positional toy traces from a sealed archive with independent primal solves."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_site_toy as toy


def identical(x, y):
    if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
        raise ArithmeticError("Failed exact replay")


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(length > 0, length, 1.0)


def primal(x, y):
    x = x.reshape(-1, x.shape[-1])
    return np.linalg.solve(np.eye(x.shape[1]) + x.T @ x, x.T @ y.ravel())


def verify_heads(h, tokens, answer, relation):
    labels = np.where(tokens % 2, 1.0, -1.0)
    equal = labels[:, ::2] * labels[:, 1::2]
    for j in range(len(toy.SITES)):
        features = unit(h[:, j].astype(float))
        left, right = features[:, ::2], features[:, 1::2]
        pairs = np.dstack((abs(left - right), left * right))
        for i in range(len(h)):
            keep = np.arange(len(h)) != i
            for x, y, weights in ((features, labels, answer), (pairs, equal, relation)):
                v = primal(x[keep], y[keep])
                if abs(v - weights[i, j]).max() > 1e-11:
                    raise ArithmeticError("Bad training split or weights")


def validate_update(h, delta, w, r, sign, n, eps):
    """One independent scalar reference, inspecting each pair in isolation."""
    base = h.astype(float)
    after = (h + delta).astype(float)
    v = unit(w)
    u = unit(base)
    scores = u @ w
    observed = unit(after) @ w
    bound = 0.0
    max_ratio = 0.0
    for i in range(0, 8, 2):
        a, b = u[i : i + 2]
        relation = r[: len(w)] @ abs(a - b) + r[len(w) :] @ (a * b)
        short = min(np.linalg.norm(base[i]), np.linalg.norm(base[i + 1]))
        for target, source in ((i, i + 1), (i + 1, i)):
            s = 0.0
            if abs(scores[target]) < abs(scores[source]):
                s = (
                    sign
                    * np.sign(scores[source])
                    * max(-1.0, min(1.0, relation))
                    * 0.05
                    * short
                    / n
                )
            step = delta[target].astype(float)
            if np.linalg.norm(step - s * v) > eps * max(short, 1e-20):
                raise ArithmeticError("Spurious write or incorrect size")
            if short:
                max_ratio = max(max_ratio, np.linalg.norm(step) / short)
            z = base[target]
            length2 = z @ z + 2 * s * (v @ z) + s * s * (v @ v)
            direct = (z @ w + s * (v @ w)) / np.sqrt(length2) if length2 > 0 else 0.0
            bound = max(bound, abs(direct - observed[target]))
    if bound > eps or max_ratio > 0.05 / n + eps:
        raise ArithmeticError("Projected score mismatch or cap violation")
    return bound, max_ratio


def check(x, name, n=8):
    eps = toy.EPS[name]

    def get(key, shape, dtype=name):
        a = x[key]
        if a.shape != shape or a.dtype != np.dtype(dtype) or not np.isfinite(a).all():
            raise ValueError("Invalid " + key)
        return a

    h = get("states", (n, 4, 8, 8))
    b = get("baseline", (n, 8))
    w = get("answer", (n, 4, 8), "float64")
    r = get("relation", (n, 4, 16), "float64")
    token = get("token", (n, 8), "int64")
    verify_heads(h, token, w, r)
    rows = []
    for k, plan in enumerate(toy.PLANS):
        idx = [toy.SITES.index(j) for j in plan]
        shape = (n, 4, len(plan), 8, 8)
        pre = get(f"{k}_states", shape)
        d = get(f"{k}_deltas", shape)
        m = get(f"{k}_margin", (n, 4, 8))
        for t in (pre, d, m):
            identical(t[:, 0], t[:, 3])
        identical(pre[:, 2], h[:, idx])
        identical(m[:, 2], b)
        if np.count_nonzero(d[:, 2]):
            raise ArithmeticError("Deletion failed")
        for mode in range(4):
            identical(pre[:, mode, 0], h[:, idx[0]])
        err, ratio = 0.0, 0.0
        for i in range(n):
            for mode, sign in enumerate((1, -1, 0, 1)):
                for t, j in enumerate(idx):
                    diff, step = validate_update(
                        pre[i, mode, t],
                        d[i, mode, t],
                        w[i, j],
                        r[i, j],
                        sign,
                        len(plan),
                        eps,
                    )
                    err = max(err, diff)
                    ratio = max(ratio, step)
        rows.append(
            {
                "plan": list(plan),
                "changedMargin": int(np.count_nonzero(m[:, 0] != b)),
                "changedSign": int(np.count_nonzero((m[:, 0] > 0) != (b > 0))),
                "reverseSignVsWrite": int(
                    np.count_nonzero((m[:, 1] > 0) != (m[:, 0] > 0))
                ),
                "reverseSignVsBase": int(np.count_nonzero((m[:, 1] > 0) != (b > 0))),
                "activeWrites": np.any(d[:, 0] != 0, axis=-1).sum(axis=(0, 2)).tolist(),
                "laterStatesChanged": np.any(pre[:, 0] != h[:, idx], axis=-1)
                .sum(axis=(0, 2))
                .tolist(),
                "maxAbsProjectionError": float(err),
                "maxRatio": float(ratio),
                "exactDeletionAndReplay": True,
            }
        )
    return rows


def audit(folder, seal):
    path = folder / "toy.json"
    a = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **toy.meta(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected experiment")
    report = {"seal": seal, "registration": toy.REG}
    for name in toy.EPS:
        subset = {
            k.removeprefix(name + "_"): v
            for k, v in a.items()
            if k.startswith(name + "_")
        }
        report[name] = check(subset, name)
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
