"""R5525. Minimize ridge loss plus the mean positive excess in the guards."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

REG = "042ee875fdf663800855cc0e5b6d477e77fe31fa"
LOCK = "a2078629cc3f3b64ee30d8962359a2e4cb9ce4edc043e6cd3a3962332cecbbf5"
ROOT = Path(__file__).resolve().parents[1] / "results"
DEST = ROOT / "rtm-autoresearch-5525-confirmation-penalty.json"
PENALTY = 0.05
DEN = 3 * 256 * 64
TOL = 1e-10


def loss(moment, x):
    return (moment[..., :-1] @ x - 2 * moment[..., -1]) @ x


def box_step(w, gradient, curvature, cap):
    """Solve the local concave quadratic with explicit active bounds."""
    n = len(w)
    damping = max(float(np.trace(curvature)) / n * 1e-10, 1e-14)
    Q = (curvature + curvature.T) * 0.5 + damping * np.eye(n)
    point = w.copy()
    fixed = ((w == 0) & (gradient <= 0)) | ((w == cap) & (gradient >= 0))
    for _ in range(6 * n):
        free = ~fixed
        if free.any():
            rhs = gradient[free] - Q[free][:, fixed] @ (point - w)[fixed]
            change = np.linalg.solve(Q[free][:, free], rhs)
            target = w[free] + change
            below = target < 0
            above = target > cap
            if (below | above).any():
                x = point[free]
                frac = np.full(len(x), np.inf)
                frac[below] = x[below] / (x[below] - target[below])
                frac[above] = (cap - x[above]) / (target[above] - x[above])
                j = int(frac.argmin())
                point[free] = np.clip(x + frac[j] * (target - x), 0, cap)
                at = np.flatnonzero(free)[j]
                point[at] = cap if above[j] else 0.0
                fixed[at] = True
                continue
            point[free] = target
        residual = gradient - Q @ (point - w)
        violation = np.where(fixed, np.where(point == 0, residual, -residual), 0.0)
        if violation.max() <= 1e-12:
            break
        fixed[violation.argmax()] = False
    return point - w


def minimize(base, groups, denominator=DEN, tol=TOL):
    """Box-constrained dual with a primal gap check and coordinate fallback.

    Moments are unnormalized for the base. Group moments are multiplied by
    denominator / window count. All returned losses are normalized.
    """
    d = base.shape[0]
    k = len(groups)
    if (
        k == 0
        or denominator <= 0
        or base.shape != (d, d + 1)
        or groups.shape != (k, d, d + 1)
        or not np.isfinite(base).all()
        or not np.isfinite(groups).all()
    ):
        raise ValueError("Expected aligned finite training moments")
    a = base.copy()
    a[:, :-1] += PENALTY * np.eye(d)
    cap = 1 / k
    weights = np.zeros(k)
    flat = groups.reshape(k, -1)

    def solve(w):
        h = a + (w @ flat).reshape(d, d + 1)
        b = np.linalg.solve(h[:, :d], h[:, d])
        return b, h, -b @ h[:, d]

    def certify(b, h, w, grad, step):
        f = float(loss(a, b))
        residual = h[:, :d] @ b - h[:, d]
        primal = (f + np.maximum(grad, 0).mean()) / denominator
        lower = (f + w @ grad - residual @ residual / PENALTY) / denominator
        gap = primal - lower
        assert gap >= -1e-14
        return {
            "upper": float(primal),
            "lower": float(lower),
            "gap": float(gap),
            "ridge": f / denominator,
            "excess": (grad / denominator).tolist(),
            "weights": w.tolist(),
            "iterations": step,
            "normalResidual": float(np.linalg.norm(residual)),
        }

    for step in range(1501):
        beta, h, bound = solve(weights)
        grad = loss(groups, beta)
        cert = certify(beta, h, weights, grad, step)
        if cert["gap"] <= tol:
            return beta, cert
        remaining = np.maximum(grad, 0) * cap - weights * grad
        deriv = groups[:, :, :d] @ beta - groups[:, :, d]
        curvature = 2 * deriv @ np.linalg.solve(h[:, :d], deriv.T)
        delta = box_step(weights, grad, curvature, cap)
        slope = grad @ delta
        moved = False
        if slope > 1e-12 * remaining.max() and step % 10 != 9:
            scale = 1.0
            for _ in range(14):
                trial = np.clip(weights + scale * delta, 0, cap)
                if solve(trial)[2] >= bound + 1e-4 * scale * slope:
                    weights = trial
                    moved = True
                    break
                scale *= 0.5
        if moved:
            continue
        # The derivative in one weight decreases monotonically.
        j = int(remaining.argmax())
        trial = weights.copy()
        trial[j] = cap if grad[j] > 0 else 0.0
        check = loss(groups[j], solve(trial)[0])
        if check * grad[j] < 0:
            lo, hi = sorted([weights[j], trial[j]])
            for _ in range(50):
                trial[j] = (lo + hi) / 2
                if loss(groups[j], solve(trial)[0]) > 0:
                    lo = trial[j]
                else:
                    hi = trial[j]
        weights = trial
    raise RuntimeError(f"Unresolved duality gap {cert['gap']}")


def report():
    import rtm_carry_online_budget_confirmation_penalty_moments as saved

    assert saved.REG == REG and saved.LOCK == LOCK and saved.r.base.PENALTY == PENALTY
    assert saved.r.source.sha(saved.prev.DEST) == LOCK
    doc = json.loads(saved.prev.DEST.read_text())
    with np.load(saved.DEST) as pack:
        assert (
            int(pack["run"]) == 5525
            and str(pack["registration"]) == REG
            and str(pack["source"]) == LOCK
        )
        assert tuple(pack["views"]) == saved.r.VIEWS
        assert list(pack["windows"]) == doc["windows"][1:]
        base = saved.unpack(pack["base"])
        groups = saved.unpack(pack["groups"])
        den = pack["counts"]
        assert den.shape == (4, 40) and (den > 0).all()
    old = saved.g.solve(base)
    err = float(abs(old - np.asarray(doc["beta"])).max())
    assert err < 1e-9
    beta = np.zeros_like(old)
    audits = []
    for fold in range(4):
        row = []
        for j in range(len(saved.r.VIEWS)):
            stats = groups[fold, j] * (DEN / den[fold, :, None, None])
            beta[fold, j], audit = minimize(base[fold, j], stats)
            assert audit["gap"] <= TOL
            row.append(audit)
            print(fold, j, audit["iterations"], audit["gap"], flush=True)
        audits.append(row)
    assert not beta[:, 5, 58:].any()
    return {
        "registration": REG,
        "source": LOCK,
        "run": 5525,
        "moments": saved.r.source.sha(saved.DEST),
        "views": saved.r.VIEWS,
        "windows": doc["windows"][1:],
        "axes": {
            "beta": "excludedPanel view feature",
            "audit": "excludedPanel view",
            "weights": "environment schedule error window",
        },
        "beta": beta.tolist(),
        "betaTransfer": beta.mean(0).tolist(),
        "audit": audits,
        "denominator": DEN,
        "penalty": PENALTY,
        "unpenalizedError": err,
        "tolerance": TOL,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    result = report()
    body = (json.dumps(result, allow_nan=False, sort_keys=True) + "\n").encode()
    if not DEST.exists():
        with DEST.open("xb") as f:
            f.write(body)
    assert DEST.read_bytes() == body
    print(sha256(body).hexdigest(), flush=True)
