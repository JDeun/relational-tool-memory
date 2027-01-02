"""R5686. Check simultaneous feasibility on the independent many-pair population."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_unrelated as old

bound, source, check = old.old.bound, old.source, old.check
REG = "1a5f43a9593c2273a1a3fd0ec6f777ba9a62be98"
LOCK = "fa3a66c649b373a164fa6efd06771abfe97527aeea2b72bd7fe383ab434e04f5"
DEST = check.ROOT / "rtm-autoresearch-5686-confirmation-source-pair_feasible.json"
RAW = DEST.with_suffix(".npz")
TOL = 1e-10


def decide(alpha, loss, lower, caps):
    if (
        loss.shape != (len(alpha), 2)
        or lower.shape != alpha.shape
        or not np.isfinite(loss).all()
    ):
        raise ValueError("Incomplete frontier")
    allowed = bound.ceiling(alpha, caps)
    excess = lower - allowed
    maximum = int(np.argmax(excess))
    impossible = bool(excess[maximum] > TOL)
    feasible = (np.column_stack((loss, loss.mean(1))) <= caps).all(1)
    if impossible and feasible.any():
        raise ArithmeticError("Inconsistent frontier")
    return {
        "caps": caps.tolist(),
        "impossible": impossible,
        "feasible": alpha[feasible].tolist(),
        "weight": float(alpha[maximum]),
        "minimum": float(lower[maximum]),
        "ceiling": float(allowed[maximum]),
        "excess": float(excess[maximum]),
    }, allowed


def report():
    source.prev.verify(old.DEST, LOCK)
    alpha = bound.ALPHA
    requirements = []
    names = old.base.old.NAMES
    with np.load(old.RAW) as f:
        for name in names:
            s = f["independent_" + name + "_scores"]
            full = s[:, :, :2, :, 0, 0, :, 3].mean((1, 3, 4))
            recent = s[:, :, :2, :, 0, 1, :, 3].mean((1, 2, 3, 4))
            requirements.append(
                np.stack((full[:, 0] + 0.005, full[:, 1] - 0.02, recent - 0.001), 1)
            )
    caps = np.stack(requirements)
    raw = {"caps": caps, "alpha": alpha}
    scores = []
    bounds = []
    for n in old.SIZES:
        hit = old.law(n, old.RATES, old.REGIMES[:2]).mean(1)
        joint = 0.5 * np.stack((hit[:, ::-1], hit), axis=-1).reshape(2, -1, 2)
        score, lower, p, inspect = bound.frontier(joint, alpha)
        scores.append(score)
        bounds.append(lower)
        raw.update(
            {
                k + str(n): x
                for k, x in {"law": joint, "forecast": p, "inspect": inspect}.items()
            }
        )
    scores = np.stack(scores)
    bounds = np.stack(bounds)
    loss = scores[..., 3].mean((0, 2))
    lower = bounds.mean((0, 2))
    support = loss[:, 0] * alpha[:, None] + loss[:, 1] * (1 - alpha[:, None])
    np.testing.assert_allclose(support.min(1), lower, rtol=0, atol=1e-12)
    np.testing.assert_allclose(loss[:, 0], loss[::-1, 1], rtol=0, atol=1e-12)
    if (lower[1:-1] < (lower[:-2] + lower[2:]) / 2 - 1e-12).any():
        raise ArithmeticError("Non-concave frontier")
    decisions, allowed = zip(
        *(decide(alpha, loss, lower, c) for c in caps.reshape(-1, 3)), strict=True
    )
    common, common_max = decide(alpha, loss, lower, caps.min((0, 1)))
    raw.update(
        scores=scores,
        bounds=bounds,
        loss=loss,
        lower=lower,
        allowed=np.stack(allowed),
        commonMax=common_max,
    )
    doc = {
        "run": 5686,
        "registration": REG,
        "source": LOCK,
        "names": names,
        "seeds": old.base.old.old.live.fusion.SEEDS,
        "sizes": old.SIZES,
        "rates": old.RATES,
        "fields": bound.FIELDS,
        "prices": old.cost.PRICES,
        "tolerance": TOL,
        "perSeed": decisions,
        "common": common,
        "allImpossible": all(t["impossible"] for t in decisions),
        "balanced": float(lower[50]),
        "auditMax": float(abs(np.diag(support) - lower).max()),
        "axes": {
            "scores": "size alpha price regime field",
            "regimes": "stay, reverse",
            "bounds": "size alpha price",
            "loss": "alpha regime",
            "caps": "backbone seed (stay, reverse, mean)",
            "allowed": "backbone-major seed index, alpha",
            "perSeed": "backbone-major seed index",
            "law": "regime observation label",
            "forecast": "alpha observation",
            "inspect": "alpha observation price",
            "observation": "flattened positive votes, old hits, recent hits in C order",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "names",
            "seeds",
            "sizes",
            "rates",
            "fields",
            "prices",
            "tolerance",
        ),
    )
