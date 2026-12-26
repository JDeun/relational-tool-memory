"""R5931. Price one observed reply and score only the other three descriptions."""

import numpy as np

ARMS = (
    "joint",
    "episode",
    "relation",
    "sham",
    "off",
    "dot",
    "similarity",
    "base",
    "uniform",
    "skip",
)
RATES = (0.0, 0.25, 0.5)
PRICE = 0.04
_TOOLS = 24
_OTHERS = np.nonzero(~np.eye(4, dtype=bool))[1].reshape(4, 3)


def _frozen(v):
    prob = np.asarray(v["prob"])
    if (
        prob.shape != (2, len(ARMS), len(RATES), _TOOLS, 4, 2, 3)
        or prob.dtype.kind != "f"
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError("Invalid frozen response table")
    # The skip branch cannot condition on the report or the assumed noise.
    # Every uninformative report must reduce to this same pre-purchase forecast.
    before = prob[:, -1:, :1, :, :, :1, :]
    if not (prob[:, -1:] == before).all() or not (prob[:, :, 2:] == before).all():
        raise ValueError("Information in a report-blind forecast")
    return prob.astype(np.float64, copy=False)


def _binary(events, field):
    bits = np.asarray(events[field])
    if bits.shape != (_TOOLS, 4) or bits.dtype != bool or not (bits.sum(-1) == 2).all():
        raise ValueError("Expected two replies per message in " + field)
    return bits


def _select(prob, reply):
    # At tool t and inspection i only reply[t,i] can select the forecast.
    # True denotes the first diagnostic, stored in report slot zero.
    return np.where(reply[..., None], prob[..., 0, :], prob[..., 1, :])


def _correct(prob, reply, original, wrong):
    # Retract the bad report to the no-evidence state. Reinsert the actual
    # observation by lookup, independently of the original vectorized selector.
    current = wrong.copy()
    current[...] = prob[:, -1:, :1, :, :, 0, :]
    for t, i in np.ndindex(_TOOLS, 4):
        slot = int(not reply[t, i])
        current[..., t, i, :] = prob[..., t, i, slot, :]
    axes = (-3, -2, -1)
    changed = wrong != original
    errors = np.abs(current - original)
    if errors.any():
        raise ValueError("Corrected forecast failed to recover")
    return {
        "changed": changed.sum(axis=axes),
        "restored": (changed & (errors == 0)).sum(axis=axes),
        "restoreError": errors.max(axis=axes),
    }


def _paired(difference):
    mean = difference.mean(axis=-1)
    se = difference.std(axis=-1, ddof=1) / np.sqrt(_TOOLS)
    return mean, se


def aggregate(v, events):
    """Return costs by model, arm and rate. Only the tool axis provides replicates."""
    prob = _frozen(v)
    reply = _binary(events, "reply")
    correct, wrong = _select(prob, reply), _select(prob, ~reply)
    restored = _correct(prob, reply, correct, wrong)

    # The separate target run verifies the original clean observation. No target
    # participates in choosing which conditional probabilities to use.
    truth = _binary(events, "truth")
    if not np.array_equal(truth, reply):
        raise ValueError("Independent target and clean observation disagree")
    target = truth[:, _OTHERS]
    clean_loss = np.square(correct - target).mean(axis=(-2, -1))
    wrong_loss = np.square(wrong - target).mean(axis=(-2, -1))
    q = np.asarray(RATES)[None, None, :, None]
    fees = np.full((1, len(ARMS), 1, 1), PRICE / 3)
    fees[:, -1] = 0
    tool = (1 - q) * clean_loss + q * wrong_loss + fees
    delta, se = _paired(tool - tool[:, :1])
    passes = (delta >= 0.005) & (delta - 2 * se > 0)
    qualified = passes[:, 1:, :2].all(axis=1)
    # Simulate actual error 1/4 but use the branch fitted for a perfect report.
    trust = 0.75 * clean_loss[:, :, 0] + 0.25 * wrong_loss[:, :, 0] + fees[:, :, 0]
    trust_delta, trust_se = _paired(trust - tool[:, :, 1])
    return {
        "tool": tool,
        "cost": tool.mean(axis=-1),
        "delta": delta,
        "se": se,
        "passes": passes,
        "qualified": qualified,
        "candidate": np.asarray(qualified.all()),
        "trustTool": trust,
        "trustCost": trust.mean(axis=-1),
        "trustDelta": trust_delta,
        "trustSE": trust_se,
        **restored,
    }
