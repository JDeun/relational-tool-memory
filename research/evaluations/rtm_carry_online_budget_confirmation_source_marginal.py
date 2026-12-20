"""R5625. Integrate independent calibration outcomes under a fixed R5622 law."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_shift as shift

FIELDS = ("brier", "excess", "falseMass", "missedMass", "transitionError")


def _pairs(law):
    """Pool the four bit complements for each of agreement and conflict."""
    summary, mass, target, required = law
    n = summary["n"]
    if (
        mass.shape != (n + 1, 8)
        or target.shape != mass.shape
        or required.shape != (n + 1,)
        or required.dtype.kind != "b"
        or not (mass > 0).all()
        or not abs(mass.sum() - 1) < 1e-12
        or not ((0 <= target) & (target <= 1)).all()
    ):
        raise ValueError("Invalid evaluation population")
    # Use probability that R is correct. Complementing both the label and
    # forecast leaves Brier and conditional variance unchanged.
    truth = np.where(shift.E == shift.R, target, 1 - target)
    paired = []
    for take in (~shift.CONFLICT, shift.CONFLICT):
        values = truth[:, take]
        if not (np.abs(values - values[:, :1]) < 1e-12).all():
            raise ValueError("The law lacks complementary replies")
        paired.append((mass[:, take].sum(1), values[:, 0]))
    conflict = paired[1][0].sum()
    if (
        not 0 < conflict < 1
        or not abs(conflict - summary["conflictMass"]) < 1e-12
        or not np.array_equal(required, paired[1][1] < 0.5)
        or not abs((mass * target * (1 - target)).sum() - summary["bayes"]) < 1e-12
    ):
        raise ValueError("Invalid conflict denominator, rule or Bayes risk")
    return paired, conflict


def _wrong_decision(mean, rate, required, ties):
    """Compare both strict directions, retaining R at exact ties."""
    # The two means sum to one. Near a floating point boundary, use the exact
    # R5622 expression and reduction order separately for both directions.
    wrong = (mean < 0.5) != required
    near = np.abs(mean - 0.5) < 1e-13
    if near.any():
        near &= ~ties.all(axis=(2, 3))
        if near.any():
            a = rate.transpose(0, 1, 4, 2, 3)[near]
            p = shift.combine(a[..., None], shift.E, shift.R, shift.Q)
            # Preserve R5622's nontrivial k axis. Dropping it changes NumPy's
            # summation order when opposite head decisions cancel to one ulp.
            grid = np.broadcast_to(p[..., None, :], (*p.shape[:-1], 2, 8))
            down, up = [
                grid[..., take].mean((1, 2, 4))[:, 0] for take in (shift.DOWN, shift.UP)
            ]
            wrong[near] = ((down < 0.5) != required) | ((up > 0.5) != required)
    return wrong


def marginal(logits, law, estimates, weights):
    """Return [repeat, arm, field] after integrating calibration bins and history.

    The last axis of estimates indexes calibration outcomes. Its preceding
    axes broadcast to [repeat, arm, writer, rotation]. The calibration index
    is shared across all heads and k values when checking the decision rule.
    """
    logits, estimates, weights = (
        np.asarray(a, dtype=np.float64) for a in (logits, estimates, weights)
    )
    if (
        logits.ndim != 5
        or logits.shape[2:] != (5, 3, 2)
        or not np.isfinite(logits).all()
        or weights.ndim != 1
        or not (weights >= 0).all()
        or not abs(weights.sum() - 1) < 1e-12
        or not ((0 <= estimates) & (estimates <= 0.25)).all()
    ):
        raise ValueError("Invalid event logits, calibration weights or assumed risk")
    pairs, conflict = _pairs(law)
    summary, _, _, required = law
    n = summary["n"]
    size = (*logits.shape[:-1], len(weights))
    scale = np.broadcast_to(0.2 * (1 - 2 * estimates), size)
    brier, excess, false, missed = np.zeros((4, *size[:2]))
    wrong = np.zeros((*size[:2], len(weights)), dtype=bool)
    # Stream k. Three reusable arrays replace the full k × calibration ×
    # observation grid. Neither probabilities nor decisions are sampled.
    rate = np.empty(size)
    p = np.empty(size)
    work = np.empty(size)

    def integrate(x):
        return (x.mean(axis=(2, 3)) * weights).sum(-1)

    for k in range(n + 1):
        z = k * logits[..., :1] + (n - k) * logits[..., 1:]
        np.multiply(scale, np.tanh(0.5 * z), out=rate)
        rate += 0.7
        for disagree, (mass, target) in enumerate(pairs):
            # The conditional likelihood for Q given R correct is a or 1-a.
            # For either case the denominator is 0.2 + 0.6 * likelihood.
            if disagree:
                np.subtract(1, rate, out=p)
            else:
                np.copyto(p, rate)
            np.multiply(0.6, p, out=work)
            work += 0.2
            if not work.min() > 0:
                raise ArithmeticError("Invalid conditional denominator")
            p *= 0.8
            p /= work
            if disagree:
                np.subtract(rate, 0.8, out=work)
                np.abs(work, out=work)
                ties = work < 1e-15
                p[ties] = 0.5
            mean = p.mean(axis=(2, 3))
            if disagree:
                wrong |= _wrong_decision(mean, rate, required[k], ties)
                if required[k]:
                    missed += mass[k] * integrate(p >= 0.5)
                else:
                    false += mass[k] * integrate(p < 0.5)
            t = target[k]
            np.square(p, out=work)
            brier += mass[k] * (
                integrate(work) + t * (1 - 2 * (mean * weights).sum(-1))
            )
            np.subtract(p, t, out=work)
            np.square(work, out=work)
            excess += mass[k] * integrate(work)
    if not (np.abs(brier - summary["bayes"] - excess) < 1e-12).all():
        raise ArithmeticError("Conditional risk decomposition failed")
    return np.stack(
        (brier, excess, false / conflict, missed / conflict, (wrong * weights).sum(-1)),
        axis=-1,
    )
