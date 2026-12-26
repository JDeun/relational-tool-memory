"""R5379. Audit constrained optima with dense matrices and test a common table."""

import json

import numpy as np
import rtm_carry_online_budget_stream_ceiling as old

REG = "2c0355c611be7ed4111fd367ce8e4b3682b3c345"
LOCK = "4425724c81d9c9ea798680f287eb09e67a933ffab3de70fbc26c65db0192a499"


def matrix(rows):
    # g(q) = k + l'q - q'Hq with q flattening (a,t_1,...,t_24) twice.
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != 149 or not np.isfinite(rows).all():
        raise ValueError("Invalid quadratic")
    H = np.zeros((len(rows), 50, 50))
    L = np.zeros((len(rows), 50))
    for s in range(2):
        i = 25 * s
        ix = np.arange(i + 1, i + 25)
        block = rows[:, 1 + 74 * s : 1 + 74 * (s + 1)]
        L[:, i] = block[:, 0]
        L[:, ix] = block[:, 2:26]
        H[:, i, i] = block[:, 1]
        H[:, ix, ix] = block[:, 50:]
        H[:, i, ix] = H[:, ix, i] = block[:, 26:50] / 2
    return rows[:, 0], L, H


def gains(data, q):
    k, L, H = data
    return k + L @ q - np.einsum("i,nij,j->n", q, H, q)


def feasible(x):
    return (
        x.shape == (2, 25)
        and (x >= 0).all()
        and (x <= x[:, :1]).all()
        and (x <= 1).all()
    )


def audit(obj, guards, cert):
    data = matrix(np.vstack([obj, guards]))
    w = np.r_[1.0, cert["dual"]]
    p = np.array(cert["point"])
    q = np.array(cert["peak"])
    if not (
        feasible(p) and feasible(q) and (w >= 0).all() and len(w) == 1 + len(guards)
    ):
        raise ValueError("Invalid witness")
    g = gains(data, p.ravel())
    assert g[1:].min() >= -1e-15
    _, L, H = data
    h = np.einsum("n,nij->ij", w, H)
    eigen = float(np.linalg.eigvalsh(h).min())
    assert eigen >= -1e-14
    grad = (w @ L - 2 * h @ q.ravel()).reshape(2, 25)
    support = sum(max(0.0, row[0] + sum(max(0.0, t) for t in row[1:])) for row in grad)
    slack = support - (grad * q).sum()
    # ||x-q||^2 <= 50 even if roundoff made the Hessian slightly indefinite.
    upper = float(w @ gains(data, q.ravel()) + max(0.0, slack) + 50 * max(0.0, -eigen))
    err = max(
        abs(upper - cert["upper"]),
        abs(float(g[0]) - cert["lower"]),
        abs(float(g[1:].min()) - cert["minimum"]),
    )
    assert err < 1e-12 and g[0] <= upper + 1e-15
    return {
        "lower": float(g[0]),
        "upper": upper,
        "error": err,
        "eigen": eigen,
        "minimum": float(g[1:].min()),
    }


def panels(d, j, m):
    main, guards = [], []
    for k in sorted(d["terms"]):
        terms = np.asarray(d["terms"][k])[:, :, m, j].reshape(6, 2, -1)
        base = np.asarray(d["gains"][k])[:, :, m, d["methods"].index("prev_odds")]
        data = np.concatenate([base[:, :, None], terms], axis=2)
        main.extend(data[0])
        guards.extend(data[1:].reshape(10, -1))
    return np.mean(main, 0), np.stack(guards)


def shared(main, guards, anchor, limits):
    # Use upper direct bounds for the feasible margin and lower ones for the dual.
    low, high = 0.0, 1.0
    best, bound = -np.inf, np.inf
    for i in range(32):
        alpha = (low + high) / 2
        w = np.array([alpha, 1 - alpha])
        obj = w @ main
        fit = old.certify(obj, guards, anchor)
        check = audit(obj, guards, fit)
        values = gains(matrix(main), np.array(fit["point"]).ravel())
        margins = values - limits[:, 1]
        if margins.min() > best:
            best = float(margins.min())
            point = fit["point"]
            achieved = values.tolist()
        upper = float(check["upper"] - w @ limits[:, 0])
        if upper < bound:
            bound = upper
            certificate = {"weight": float(alpha), "fit": fit, "audit": check}
        assert best <= bound + 1e-15
        if bound - best <= 1e-13:
            break
        if margins[0] > margins[1]:
            high = alpha
        else:
            low = alpha
    return {
        "point": point,
        "values": achieved,
        "limits": limits.tolist(),
        "lower": best,
        "upper": bound,
        "possible": best > 1e-12,
        "impossible": bound <= 0.0,
        "certified": bound - best <= 1e-12,
        "iterations": i + 1,
        "certificate": certificate,
    }


def report(path=old.ROOT / "rtm-autoresearch-5378-stream-ceiling.json"):
    ref = old.read(path, LOCK)
    d = old.read(old.ROOT / "rtm-autoresearch-5377-stream-pooled.json", old.LOCK)
    learned = old.read(old.ROOT / "rtm-autoresearch-5373-stream-refit.json", old.REFIT)
    assert ref["sources"] == [old.LOCK, old.REFIT]
    checks = {}
    for j, arm in enumerate(d["termArms"]):
        panels_by_model = [panels(d, j, m) for m in range(2)]
        for group in ((0,), (1,), (0, 1)):
            key = "+".join(d["arms"][m] for m in group)
            obj = np.mean([panels_by_model[m][0] for m in group], axis=0)
            guards = np.vstack([panels_by_model[m][1] for m in group])
            cert = ref["results"][key][arm]
            check = audit(obj, guards, cert)
            assert check["upper"] - check["lower"] <= 1e-12
            checks.setdefault(key, {})[arm] = check
    limits = np.array(
        [[checks[m]["other"][k] for k in ("lower", "upper")] for m in d["arms"]]
    )
    assert all(
        checks[m]["other"]["lower"] > checks[m]["direct"]["upper"] for m in d["arms"]
    )
    mains, guards = zip(*(panels(d, 0, m) for m in range(2)), strict=True)
    a = np.asarray(d["fixed"])[:, None]
    anchor = np.column_stack([a, a * np.asarray(learned["rates"][1][0])])
    result = shared(np.stack(mains), np.vstack(guards), anchor, limits)
    return {
        "run": 5379,
        "registration": REG,
        "postHoc": True,
        "sources": [LOCK, old.LOCK, old.REFIT],
        "arms": d["arms"],
        "checks": checks,
        "result": result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
