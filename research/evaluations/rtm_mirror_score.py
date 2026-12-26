"""R5930. Measure and explain the cost of incorrect reversal at fixed inspections."""

import numpy as np
import rtm_concordance_verify as replay
import rtm_mirror_plan as mirror

plan = mirror.plan
DEST = plan.data.prior.file(5930, "mirror-score")


def decomposition(d, e, prior):
    """Difference in expected Brier risk at a calibrated reversal prior."""
    if not 0 <= prior <= 1:
        raise ValueError("Invalid prior")
    return d**2 + 2 * (1 - 2 * prior) * d * e


def summarize(x):
    mean = x.mean(-1)
    se = x.std(axis=-1, ddof=1) / np.sqrt(x.shape[-1])
    return mean, se, (mean >= 0.005) & (mean > 2 * se)


def compute(v, a, r):
    prob = v["prob"]
    n, methods = prob.shape[:2]
    d = v["offset"]
    err = prob[:, :, 0] - r["truth"][0, 0].astype(float)
    penalty = decomposition(d, err, 0.25)
    tool = penalty.reshape(n, methods, 12, 4).mean(-1)
    exact = np.zeros_like(r["tool"])
    for i, j in np.ndindex(n, methods):
        exact[i, j] = replay.enumerate_cost(prob[i, j], v["mask"][i, j], a, r["truth"])
    diff = r["tool"] - exact
    check = np.abs(diff - tool[:, :, None, :])
    if not np.all(check <= 1e-12):
        raise ValueError("Inconsistent paired saving")
    gain, se, passes = summarize(diff)
    delta, sed, beats = summarize(exact - exact[:, :1])
    return {
        "tool": exact,
        "cost": exact.mean(-1),
        "diff": diff,
        "saving": gain,
        "se": se,
        "passes": passes,
        "vsControls": delta,
        "controlSE": sed,
        "beats": beats,
        "qualified": passes[:, 0, 1] & beats[:, 1:, 1].all(-1),
        "maxError": check.max(),
        "cross": d * err,
        "penalty": penalty,
        "err": err,
    }


def report():
    pins = plan.pins
    v = plan.io.load(mirror.DEST, pins[5929])
    for k, expected in mirror.report()[1].items():
        np.testing.assert_array_equal(v[k], expected)
    a = plan.io.load(plan.initial.DEST, pins[5925])
    r = plan.io.load(replay.score.DEST, pins[5927])
    results = compute(v, a, r)
    matched = np.stack(
        [
            replay.enumerate_cost(v["sameScale"][i], v["mask"][i, 0], a, r["truth"])
            for i in range(2)
        ]
    )
    delta, se, _ = summarize(matched - r["tool"][:, 0])
    results.update(matchedTool=matched, matchedDelta=delta, matchedSE=se)
    idx = [
        plan.ARMS.index(k)
        for k in (
            "direct",
            "externalResidual",
            "externalMix",
            "neutral",
            "semanticHybrid",
        )
    ]
    np.testing.assert_allclose(results["saving"][:, idx], 0, atol=1e-12, rtol=0)
    return {
        "run": 5930,
        "registration": mirror.REG,
        "sources": [pins[n] for n in (5925, 5927, 5929)],
        "models": plan.p.MODELS,
        "arms": plan.ARMS,
        "rules": plan.policy.RULES,
        "positiveOffsetPower": bool((v["square"][:, 0].mean(-1) > 0).all()),
        "screen": bool(results["qualified"].all()),
        "axes": "cost, saving, vsControls=model,arm,rule. tool and diff add tool. Savings positive when projection helps. vsControls positive when projected internal beats projected control. Common rule for screen.",
    }, results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.io.save(DEST, *report())
