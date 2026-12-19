"""R5378. Post-hoc bounds for two independently gated 24-cell trust tables."""

import hashlib
import json
from pathlib import Path

import numpy as np

REG = "67cbd39465acb05186f6f2f8774059e2b2db9dc9"
LOCK = "1e8b9344532d519fa07fa6e620b82366904a05e7f78345f014c2aa6c2d804a46"
REFIT = "171c5745c1deced7b1d9fdf3083e9b980e72850e9fa8cacfae4bac249e467a3b"
ROOT = Path(__file__).resolve().parents[1] / "results"


def features(z):
    a, t = z[:, :1], z[:, 1:]
    return np.r_[1.0, np.concatenate([a, -a * a, t, -a * t, -t * t], axis=1).ravel()]


def unpack(row):
    r = row[1:].reshape(2, 74)
    b, c, d = np.split(r[:, 2:], 3, axis=1)
    return r[:, 0], r[:, 1], b, c, d


def peak(row):
    u, v, b, c, d = unpack(row)
    if not np.isfinite(row).all() or (d < 0).any() or ((d == 0) & (c != 0)).any():
        raise ValueError("Invalid curvature")
    # Nonpositive Schur complement of Hessian. Bound roundoff for |delta a| <= 1.
    gap = np.divide(c * c, 4 * d, out=np.zeros_like(c), where=d > 0).sum(1) - v
    if (gap > 1e-14).any():
        raise ValueError("Nonconcave gain")

    def at(x):
        lin = b - c * x[:, None]
        t = np.divide(lin, 2 * d, out=(lin > 0).astype(float), where=d > 0).clip(
            0, x[:, None]
        )
        gt = lin - 2 * d * t
        ga = u - 2 * v * x - (c * t).sum(1)
        return t, gt, ga

    lo, hi = np.zeros(2), np.ones(2)
    for _ in range(56):
        a = (lo + hi) / 2
        t, gt, ga = at(a)
        rising = ga + gt.clip(0).sum(1) > 0
        lo = np.where(rising, a, lo)
        hi = np.where(rising, hi, a)
    a = (lo + hi) / 2
    t, gt, ga = at(a)
    z = np.column_stack([a, t])
    # Maximise the tangent over 0 <= t_i <= a <= 1 in each regime.
    residual = (ga + gt.clip(0).sum(1)).clip(0) - ga * a - (gt * t).sum(1)
    extra = float((residual.clip(0) + gap.clip(0)).sum())
    upper = float(row @ features(z)) + extra
    return z, upper, extra


def certify(obj, guards, anchor, exchange=True):
    safe = guards @ features(anchor)
    if (safe <= 0).any() or not (
        (anchor >= 0).all() and (anchor <= anchor[:, :1]).all() and (anchor <= 1).all()
    ):
        raise ValueError("Need a feasible anchor")
    w = np.zeros(len(guards))
    _, free, _ = peak(obj)
    best = float(obj @ features(anchor))
    primal = anchor
    upper = np.inf
    for iteration in range(60):
        z, bound, res = peak(obj + w @ guards)
        if bound < upper:
            upper = bound
            cert = {"dual": w.tolist(), "residual": res, "peak": z.tolist()}
        slack = guards @ features(z)
        loss = np.maximum(-slack, 0)
        # Move just far enough toward the strict reference to cover floating-point noise.
        fraction = float(np.max(loss / (loss + safe)))
        for pad in (0.0, 16 * np.finfo(float).eps, 1e-13, 1e-11, 1.0):
            mix = min(1.0, fraction + pad)
            p = (1 - mix) * z + mix * anchor
            if (guards @ features(p) >= 0).all():
                break
        score = float(obj @ features(p))
        if score > best and (guards @ features(p) >= 0).all():
            best = score
            primal = p
        assert upper >= best - 1e-15
        if upper - best < 5e-14:
            break
        for i in np.union1d(np.flatnonzero(w), [int(np.argmin(slack))]):
            w[i] = 0.0
            base = obj + w @ guards

            def derivative(x, g=guards[i], row=base):
                return float(g @ features(peak(row + x * g)[0]))

            if derivative(0) >= 0:
                continue
            lo, hi = 0.0, 1.0
            while derivative(hi) < 0:
                hi *= 2
                if hi > 1e10:
                    raise ArithmeticError("Unbounded multiplier")
            for _ in range(46):
                m = (lo + hi) / 2
                if derivative(m) < 0:
                    lo = m
                else:
                    hi = m
            w[i] = hi
        # Nearly parallel guards slow down single-coordinate steps.
        # Reallocate a fixed total multiplier between the two extremes.
        active = np.flatnonzero(w)
        if exchange and len(active) > 1:
            grad = guards @ features(peak(obj + w @ guards)[0])
            i = active[np.argmax(grad[active])]
            j = active[np.argmin(grad[active])]
            if i != j:
                start = obj + w @ guards
                step = guards[j] - guards[i]
                lo, hi = 0.0, w[i]
                if step @ features(peak(start + hi * step)[0]) > 0:
                    for _ in range(46):
                        mid = (lo + hi) / 2
                        if step @ features(peak(start + mid * step)[0]) > 0:
                            hi = mid
                        else:
                            lo = mid
                w[i] -= hi
                w[j] += hi
    assert min(cert["dual"]) >= 0
    assert abs(peak(obj + np.array(cert["dual"]) @ guards)[1] - upper) < 1e-15
    return {
        **cert,
        "lower": best,
        "upper": upper,
        "certified": abs(upper - best) <= 1e-12,
        "freeUpper": free,
        "minimum": float((guards @ features(primal)).min()),
        "point": primal.tolist(),
        "iteration": iteration,
    }


def read(path, lock):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == lock
    return json.loads(raw)


def report(path=ROOT / "rtm-autoresearch-5377-stream-pooled.json", exchange=True):
    d = read(path, LOCK)
    ref = read(ROOT / "rtm-autoresearch-5373-stream-refit.json", REFIT)
    assert d["sources"][1] == REFIT and d["train"] == ref["train"]
    idx = d["methods"].index("prev_odds")
    target = d["comparison"][d["arms"][0]][2]
    outputs = {}
    error = 0.0
    for j, arm in enumerate(d["termArms"]):
        old = d["methods"].index(("prev_matched", "prev_direct", "prev_other")[j])
        a = np.array(d["fixed"])[:, None]
        anchor = np.column_stack(
            [a, a * np.array(ref["rates"][1][ref["arms"].index(arm)])]
        )
        for group in ([0], [1], [0, 1]):
            name = "+".join(d["arms"][m] for m in group)
            main, guards, labels = [], [], []
            for m in group:
                for k in d["terms"]:
                    terms = np.array(d["terms"][k])[:, :, m, j]
                    gain = np.array(d["gains"][k])[:, :, m]
                    rows = np.concatenate(
                        [gain[..., idx : idx + 1], terms.reshape(6, 2, -1)], -1
                    )
                    error = max(
                        error,
                        float(abs(rows @ features(anchor) - gain[..., old]).max()),
                    )
                    main.extend(rows[0])
                    guards.extend(rows[1:].reshape(-1, 149))
                    labels.extend(
                        f"{d['arms'][m]}/{k}/{window}/{r}"
                        for window in d["windows"][1:]
                        for r in d["rates"]
                    )
            assert len(guards) == len(group) * 40
            fit = certify(np.mean(main, 0), np.stack(guards), anchor, exchange)
            fit["active"] = [
                s for s, v in zip(labels, fit["dual"], strict=True) if v > 0
            ]
            fit["belowTarget"] = fit["upper"] < target - 1e-12
            outputs.setdefault(name, {})[arm] = fit
    assert error < 1e-12
    return {
        "run": 5378,
        "registration": REG,
        "sources": [LOCK, REFIT],
        "error": error,
        "postHoc": True,
        "arms": d["termArms"],
        "results": outputs,
        "target": target,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
