"""R5766. Audit directional information, overshoot and chronological shrinkage."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_holdout_metrics as metrics

score = metrics.score
FEE = score.loss.FEE
SOURCES = (
    "hidden",
    "preMLP",
    "coefficients",
    "product",
    "mlp",
    "rotated",
    "raw",
    "sameType",
)
ARMS = (*SOURCES, "full", "off")
REQUIRED = ("full", "off", "product", "mlp", "raw", "sameType", "rotated")


def shrink(numerator, denominator, hist):
    if numerator.shape != denominator.shape or hist.shape != (len(numerator), 32):
        raise ValueError("Expected paired gain components and 32 past rows")
    coefficients = np.zeros_like(numerator)
    for i, row in enumerate(hist):
        prior = row[row >= 0]
        if (prior >= i).any() or len(np.unique(prior)) != len(prior):
            raise ValueError("Invalid prior")
        if len(prior) >= 8:
            ratio = numerator[prior].sum(0) / (denominator[prior].sum(0) + 0.25)
            coefficients[i] = np.clip(ratio, 0.0, 1.0)
    return coefficients


def audit(coeff, num, den, start, duration, ids):
    # Recreate the newest completed set with strict time cutoffs. Change
    # all unavailable feedback, including older jobs that are still running.
    end = start + duration
    for i, t in enumerate(start):
        ok = end < t
        ordered = np.lexsort((ids[ok], end[ok]))[::-1][:32]
        expected = np.zeros_like(coeff[i])
        if len(ordered) >= 8:
            top = np.where(ok[:, None, None, None], num, 1e6)[ok][ordered].sum(0)
            bottom = np.where(ok[:, None, None, None], den, 0.0)[ok][ordered].sum(0)
            expected = np.clip(top / (0.25 + bottom), 0, 1)
        np.testing.assert_allclose(coeff[i], expected, rtol=0, atol=1e-13)


def project(probs, y):
    idx = [metrics.ARMS.index(k) for k in (*SOURCES, "off")]
    active = probs[..., idx, :]
    before, _, after = score.loss.forecast(active)
    ask = score.loss.actions(active[..., -1, :])
    completed = (y == 0)[:, None, None, None]
    post = np.where(ask[..., None], np.where(completed, 0.0, after), before)
    return post[..., :-1], post[..., -1:], ask[..., None]


def evaluate(probs, y, start, duration, ids, hist):
    fixed, b, ask = project(probs, y)
    truth = (y == 2)[:, None, None, None]
    d = fixed - b
    num = (truth - b) * d
    den = d**2
    alpha = shrink(num, den, hist)
    audit(alpha, num, den, start, duration, ids)
    candidates = b + alpha * d
    final = np.concatenate((candidates, fixed[..., :1], b), axis=-1)
    costs = (final - truth) ** 2 + FEE * ask
    original = score.loss.score(probs, y)
    np.testing.assert_allclose(
        costs[..., -1], original[..., metrics.ARMS.index("off"), 0], rtol=0, atol=1e-13
    )
    full = (fixed - truth) ** 2 + FEE * ask
    gain = costs[..., -1:] - full
    np.testing.assert_allclose(gain, 2 * num - den, rtol=0, atol=1e-13)
    original_cost = original[..., [metrics.ARMS.index(k) for k in SOURCES], 0]
    action = full - original_cost
    np.testing.assert_allclose(
        gain + action, costs[..., -1:] - original_cost, rtol=0, atol=1e-13
    )
    g = 2 * num.mean(0)
    v = den.mean(0)
    selected = np.clip(np.divide(g, 2 * v, out=np.zeros_like(g), where=v > 0), 0.0, 1.0)
    bound = selected * g - selected**2 * v
    if np.any(bound + 1e-12 < np.maximum(g - v, 0)):
        raise ArithmeticError("Incorrect optimal constant bound")
    delta = costs[..., 1:] - costs[..., :1]
    ci = score.loss.bootstrap(delta, start)
    wins = (delta.mean(0) >= score.MARGIN) & (ci[..., 0] > 0)
    passes = wins[..., [ARMS.index(k) - 1 for k in REQUIRED]].all(axis=-1)
    summary = {
        "loss": costs.mean(0),
        "accuracy": ((final >= 0.5) == truth).mean(0),
        "G": g,
        "V": v,
        "fullGain": gain.mean(0),
        "actionGain": action.mean(0),
        "bestConstant": selected,
        "optimisticGain": bound,
        "meanTrust": alpha.mean(0),
        "nonzero": (alpha > 0).sum(0),
        "difference": delta.mean(0),
        "interval": ci,
        "wins": wins,
        "passes": passes,
    }
    doc = {
        **{k: x.tolist() for k, x in summary.items()},
        "count": int(passes.sum()),
        "rows": len(y),
        "passed": bool(passes.all()),
    }
    return doc, {
        **summary,
        "costs": costs,
        "final": final,
        "alpha": alpha,
        "ask": ask,
        "ids": ids,
        "history": hist,
        "full": fixed,
        "numerator": num,
        "squaredChange": den,
        "action": action,
    }
