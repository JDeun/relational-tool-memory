"""R5921. Hindsight bounds for per-display selection at a fixed scale and check mask."""

import numpy as np

ARMS = ("direct", "positive", "both")
OPTIONS = ("off", "lo", "hi", "loSwapped", "hiSwapped")


def limits(lo, hi, perm, truth, mask, scale):
    """Return oracle minima and attainable raw hits, using true labels only here.

    The first axis follows ARMS. Each choice indexes OPTIONS, separately for
    the two canonical displays. Ties prefer the earlier option. Every reported
    gain is the corresponding direct cost minus the fixed-policy oracle cost.
    """
    lo, hi, perm, truth, mask, scale = map(
        np.asarray, (lo, hi, perm, truth, mask, scale)
    )
    for logits in (lo, hi):
        if (
            logits.shape != (3, 224, 2)
            or logits.dtype.kind != "f"
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Expected finite logits from all three conditions")
    if not np.array_equal(lo[1], hi[1]):
        raise ValueError("No-write logits changed")
    if (
        perm.shape != (224,)
        or perm.dtype.kind not in "iu"
        or not np.array_equal(np.sort(perm), np.arange(224))
    ):
        raise ValueError("Expected a display-to-canonical permutation")
    if (
        truth.shape != (48,)
        or truth.dtype.kind not in "biu"
        or not np.isin(truth, (0, 1)).all()
        or mask.shape != (48,)
        or mask.dtype != bool
        or mask.sum() > 12
    ):
        raise ValueError("Invalid direct checks or binary answers")
    if (
        scale.ndim != 0
        or scale.dtype.kind not in "fiu"
        or not np.isfinite(scale)
        or scale < 0
    ):
        raise ValueError("Expected a nonnegative direct calibration scale")

    # The sigmoid is monotone. For either binary target, minimizing squared
    # error and maximizing raw hits both permit maximizing the signed margin.
    # The second display enters with opposite sign, so the two choices separate.
    logits = np.stack([lo[1], lo[0], hi[0], lo[2], hi[2]]).astype(np.float64)
    pair_ids = np.argsort(perm).reshape(112, 2)[64:]
    with np.errstate(over="raise", invalid="raise"):
        margins = (logits[..., 0] - logits[..., 1])[:, pair_ids]
        sign = 2 * truth.astype(np.float64) - 1
        utility = margins * sign[:, None] * [1, -1]
        choice = np.stack([utility[:n].argmax(axis=0) for n in (1, 3, 5)])
        picked = np.take_along_axis(margins, choice, axis=0)
        score = (picked[..., 0] - picked[..., 1]) / 2
    with np.errstate(over="ignore"):
        prob = np.exp(-np.logaddexp(0.0, -float(scale) * score))
    hits = (1 + np.sign(score) * sign) / 2
    error = (prob - truth) ** 2
    cost = np.where(mask, error + 0.04, 0.1875 + 0.25 * error)
    tool = cost.reshape(3, 12, 4).mean(axis=-1)
    tool_gain = tool[0] - tool
    return {
        "mean": tool.mean(axis=1),
        "gain": tool_gain.mean(axis=1),
        "correct": hits.sum(axis=1),
        "tool": tool,
        "toolGain": tool_gain,
        "cost": cost,
        "hits": hits,
        "score": score,
        "prob": prob,
        "choice": choice,
    }
