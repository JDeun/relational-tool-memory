"""R5683. Existence witnesses and supporting bounds for the observed-count experiment."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_trust as old

source, check, cost = old.source, old.check, old.cost
REG = "b3da1cc48ebc93b2b639b657f0bfa736a4a423f5"
LOCK = "5300c30b3132b6dcdb07a2985fd560c9bb4ca8209b771b4e1ce40146b999fb6a"
DEST = check.ROOT / "rtm-autoresearch-5683-confirmation-source-pair_bound.json"
RAW = DEST.with_suffix(".npz")
ALPHA = np.arange(101) / 100
FIELDS = ("inspect", "before", "after", "total")
FIXED = 80


def populations(n):
    # Unordered source votes are conditionally iid. For y=1 hits are
    # votes for 1, for y=0 the same observed vote count is n-hits.
    hit = old.law(n).mean(1)
    joint = 0.5 * np.stack((hit[:, ::-1], hit), axis=-1)
    np.testing.assert_allclose(joint.sum((1, 2, 3)), 0.5, rtol=0, atol=1e-14)
    return joint.reshape(2, -1, 2)


def ceiling(alpha, caps):
    # Maximize a*x+(1-a)*y over the intersection of the three caps
    # on expected loss. Put mass on the more heavily weighted side first.
    x, y, avg = caps
    if min(caps) < 0 or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("Invalid mixture weights or caps")
    first, second = min(x, 2 * avg), min(y, 2 * avg)
    return np.where(
        alpha >= 0.5,
        alpha * first + (1 - alpha) * min(y, 2 * avg - first),
        (1 - alpha) * second + alpha * min(x, 2 * avg - second),
    )


def explicit(joint, p, inspect, post, price):
    # Integrate each realized label and signal. This audit uses no
    # posterior variance or conditional-mean risk shortcut.
    fields = np.zeros((len(p), 2, len(FIELDS)))
    for y in (0, 1):
        mass = joint[:, :, y].T
        before = (p - y) ** 2
        fields[..., 0] += inspect @ mass
        fields[..., 1] += before @ mass
        for bit in (0, 1):
            rate = 1 - cost.FLIP if bit == y else cost.FLIP
            err = np.where(inspect, (post[bit] - y) ** 2, before)
            fields[..., 2] += rate * (err @ mass)
    fields[..., 3] = fields[..., 2] + price * fields[..., 0]
    return fields


def frontier(joint, alpha):
    if (
        joint.ndim != 3
        or joint.shape[0] != 2
        or joint.shape[-1] != 2
        or not (joint > 0).all()
        or alpha.ndim != 1
        or not ((alpha >= 0) & (alpha <= 1)).all()
    ):
        raise ValueError("Invalid count law or weights")
    np.testing.assert_allclose(joint.sum((1, 2)), 1.0, rtol=0, atol=1e-12)
    w = np.stack((alpha, 1 - alpha), axis=1)
    mixed = np.einsum("ar,rsy->asy", w, joint)
    mass = mixed.sum(-1)
    p = mixed[..., 1] / mass
    inspect, zero, one = cost._decision(p, np.array(cost.PRICES))

    # Independently derive Bayes risk after a check from the unnormalized
    # signal-label masses. Brier risk of weights a,b is ab/(a+b).
    def minimum(z):
        return z[..., 0] * z[..., 1] / z.sum(-1)

    skip = minimum(mixed)
    tested = sum(
        minimum(mixed * np.array(row))
        for row in ((1 - cost.FLIP, cost.FLIP), (cost.FLIP, 1 - cost.FLIP))
    )
    scores = []
    bounds = []
    for i, price in enumerate(cost.PRICES):
        value = explicit(joint, p, inspect[..., i], (zero, one), price)
        bound = np.minimum(skip, tested + price * mass).sum(1)
        np.testing.assert_allclose(
            (value[..., 3] * w).sum(1), bound, rtol=0, atol=1e-12
        )
        scores.append(value)
        bounds.append(bound)
    return np.stack(scores, 1), np.stack(bounds, 1), p, inspect


def thresholds():
    caps = []
    backup = []
    with np.load(old.RAW) as f:
        for name in old.old.NAMES:
            s = f[name + "_scores"]
            full = s[:, :, :, :, 0, 0, :, 3].mean((1, 3, 4))
            recent = s[:, :, :, :, 0, 1, :, 3].mean((1, 2, 3, 4))
            caps.append(
                np.stack([full[:, 0] + 0.005, full[:, 1] - 0.02, recent - 0.001], 1)
            )
            backup.append(s[:, :, :, :, 0, 2, :, 3].mean((1, 2, 3, 4)))
    return np.stack(caps), np.stack(backup)


def report():
    source.prev.verify(old.DEST, LOCK)
    requirements, backup = thresholds()
    caps = requirements.min((0, 1))
    raw = {"alpha": ALPHA, "requirements": requirements, "reference": backup}
    scores = []
    bounds = []
    for n in old.SIZES:
        law = populations(n)
        value, bound, p, act = frontier(law, ALPHA)
        scores.append(value)
        bounds.append(bound)
        raw.update(
            {
                k + str(n): x
                for k, x in {"law": law, "forecast": p, "inspect": act}.items()
            }
        )
    scores = np.stack(scores)
    bounds = np.stack(bounds)
    loss = scores[..., 3].mean((0, 2))
    lower = bounds.mean((0, 2))
    allowed = ceiling(ALPHA, caps)
    feasible = np.column_stack((loss, loss.mean(1))) <= caps
    success = feasible.all(1)
    impossible = lower > allowed + 1e-12
    if (success.any() and impossible.any()) or (
        lower[1:-1] < (lower[:-2] + lower[2:]) / 2 - 1e-12
    ).any():
        raise ArithmeticError("Inconsistent supporting bound")
    # Every feasible count policy has weighted risk at least the
    # corresponding Bayes risk, including policies designed for another prior.
    actual = loss[:, 0] * ALPHA[:, None] + loss[:, 1] * (1 - ALPHA[:, None])
    np.testing.assert_allclose(actual.min(1), lower, rtol=0, atol=1e-12)
    if (backup + 1e-12 < lower[50]).any():
        raise ArithmeticError("Reference appears below information bound")
    raw.update(
        scores=scores,
        bounds=bounds,
        loss=loss,
        lower=lower,
        allowed=allowed,
        passes=feasible,
    )
    doc = {
        "run": 5683,
        "source": LOCK,
        "registration": REG,
        "sizes": old.SIZES,
        "prices": cost.PRICES,
        "fields": FIELDS,
        "regimes": old.REGIMES,
        "requirements": requirements.tolist(),
        "caps": caps.tolist(),
        "reference": backup.tolist(),
        "feasible": ALPHA[success].tolist(),
        "impossible": ALPHA[impossible].tolist(),
        "gap": (backup - lower[50]).tolist(),
        "fixedPassed": bool(success[FIXED]),
        "fixedAlpha": float(ALPHA[FIXED]),
        "fixedLoss": loss[FIXED].tolist(),
        "fixedChecks": feasible[FIXED].tolist(),
        "balancedLoss": loss[50].tolist(),
        "balancedLower": float(lower[50]),
        "worstBoundExcess": float(np.max(lower - allowed)),
        "auditMax": float(np.max(abs(np.diag(actual) - lower))),
        "axes": {
            "scores": "size alpha price regime field",
            "bounds": "size alpha price",
            "lower": "alpha",
            "loss": "alpha regime",
            "law": "regime observation label",
            "forecast": "alpha observation",
            "inspect": "alpha observation price",
            "observation": "flattened positive votes, old hits, recent hits in C order",
            "requirements": "backbone seed (stay, reverse, average)",
            "passes": "alpha (stay, reverse, average)",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        ("run", "source", "registration", "sizes", "prices", "fields", "regimes"),
    )
