"""R5745. Paired causal-scope diagnostics with policy-level resampling."""

import numpy as np

ARMS = ("selected", "old", "all", "noRelation", "nearest", "direct")
FIELDS = ("brier", "accuracy", "loss", "probes")
FEE = 0.02
MARGIN = 0.001
DRAWS = 5000
SEED = 574500
N = 2048


def _integers(a, upper):
    x = np.asarray(a)
    if (
        x.shape != (N,)
        or x.dtype.kind not in "iu"
        or not ((x >= 0) & (x < upper)).all()
    ):
        raise ValueError("Expected one valid integer code per episode")
    return x.astype(np.int64, copy=False)


def _paired(values, policies):
    """Each sampled policy contributes all its causes and all matched arms."""
    costs = values[..., FIELDS.index("loss")]
    delta = costs[:, 1:] - costs[:, :1]
    by_policy = np.zeros((64, len(ARMS) - 1))
    np.add.at(by_policy, policies, delta)
    by_policy /= 32
    rng = np.random.Generator(np.random.PCG64(SEED))
    sample = rng.integers(64, size=(DRAWS, 64))
    means = by_policy[sample].mean(axis=1)
    bounds = np.quantile(means, [0.025, 0.975], axis=0, method="linear").T
    return by_policy, means, bounds


def evaluate(predictions, target, mechanism, policies, predicted, error, probes):
    """Score two binary outputs per episode, charging each probe only once.

    Difference and interval columns follow ARMS[1:] and are control minus
    selected. Confusion rows are true causes, columns are predicted causes.
    """
    p, target, error = map(np.asarray, (predictions, target, error))
    if (
        p.shape != (N, len(ARMS), 2)
        or p.dtype != np.float64
        or not ((0 <= p) & (p <= 1)).all()
        or target.shape != (N, 2)
        or target.dtype.kind not in "biuf"
        or not ((target == 0) | (target == 1)).all()
        or error.shape != (N,)
        or error.dtype.kind not in "iuf"
        or not np.isfinite(error).all()
        or (error < 0).any()
    ):
        raise ValueError("Invalid paired probabilities, targets or correction errors")
    mechanism = _integers(mechanism, 4)
    policies = _integers(policies, 64)
    predicted = _integers(predicted, 4)
    probes = _integers(probes, 3)
    counts = np.bincount(4 * policies + mechanism, minlength=256).reshape(64, 4)
    if not (counts == 8).all():
        raise ValueError("Each of 64 policies must have eight episodes per cause")

    truth = target[:, None, :]
    brier = ((p - truth) ** 2).mean(axis=-1)
    accuracy = np.where(p == 0.5, 0.5, (p > 0.5) == truth).mean(axis=-1)
    calls = np.broadcast_to(probes[:, None], brier.shape).copy()
    calls[:, ARMS.index("old")] = 0
    values = np.stack((brier, accuracy, brier + FEE * calls, calls), axis=-1)
    by_cause = np.stack([values[mechanism == k].mean(axis=0) for k in range(4)])
    confusion = np.bincount(4 * mechanism + predicted, minlength=16).reshape(4, 4)
    by_policy, bootstrap, interval = _paired(values, policies)
    difference = by_policy.mean(axis=0)
    wins = (difference >= MARGIN) & (interval[:, 0] > 0)
    summary = {
        "means": values.mean(axis=0),
        "byCause": by_cause,
        "confusion": confusion,
        "counts": counts,
        "difference": difference,
        "interval": interval,
        "wins": wins,
    }
    doc = {
        "arms": list(ARMS),
        "fields": list(FIELDS),
        "fee": FEE,
        "margin": MARGIN,
        "draws": DRAWS,
        "bootstrapSeed": SEED,
        "episodes": N,
        "policyCount": 64,
        "correctCauses": int(confusion.trace()),
        "causeAccuracy": float(confusion.trace() / N),
        "maxProbes": int(probes.max()),
        "maxError": float(error.max()),
        "beatsAll": bool(wins[ARMS.index("all") - 1]),
        "beatsNoRelation": bool(wins[ARMS.index("noRelation") - 1]),
        "passMechanism": bool(confusion.trace() == N and probes.max() <= 2),
        "passCorrection": bool(error.max() <= 1e-7),
        **{k: value.tolist() for k, value in summary.items()},
    }
    doc["passed"] = all(
        doc[k]
        for k in ("beatsAll", "beatsNoRelation", "passMechanism", "passCorrection")
    )
    raw = {
        "predictions": p,
        "target": target,
        "mechanism": mechanism,
        "policies": policies,
        "predicted": predicted,
        "error": error,
        "probes": probes,
        "values": values,
        "policyDifference": by_policy,
        "bootstrap": bootstrap,
        **summary,
    }
    return doc, raw
