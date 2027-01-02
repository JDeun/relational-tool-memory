"""R7520. Refit calibrated name confidence and verify matched-budget abstention."""

import numpy as np
from rtm_repair_apimemo_verify import _check


def _sigmoid(x):
    ratio = np.exp(-abs(x))
    return np.where(x >= 0, 1.0, ratio) / (1.0 + ratio)


def _slope(scores):
    """Use projected Newton steps from zero, where the curvature is largest."""
    t = 0.0
    first, second = scores.T
    for _ in range(100):
        miss = _sigmoid(-t * first)
        false_alarm = _sigmoid(t * second)
        gradient = t - first @ miss + second @ false_alarm
        prob = _sigmoid(t * scores)
        curvature = 1 + np.sum(scores**2 * prob * (1 - prob))
        updated = float(np.clip(t - gradient / curvature, 0.0, 16.0))
        if abs(updated - t) <= 1e-14:
            return updated
        t = updated
    raise ArithmeticError("Calibration did not converge")


def decisions(old, x):
    t = np.asarray(old["requested"], dtype=float)
    q = np.asarray(x["questions"], dtype=float)
    parsed = np.asarray(x["parsed"])
    if (
        t.shape != (2, 32, 2, 2)
        or q.shape != (2, 32, 2, 2, 4)
        or parsed.shape != (32, 2, 2)
        or not np.isin(parsed, [-1, 1]).all()
        or not np.isfinite(t).all()
        or not np.isfinite(q[..., 1]).all()
    ):
        raise ValueError("Invalid calibration or request")
    slope = np.empty((2, 2))
    prob = np.empty((2, 32, 2, 2, 2))
    for m, l in np.ndindex(2, 2):
        slope[m, l] = _slope(t[m, :, l])
        prob[m, :, l] = _sigmoid(
            slope[m, l] * q[m, :, l, None, :, 1] * parsed[:, l, :, None]
        )
    follow = x["gates"][..., 2]
    read = np.take(x["paths"], [0, 4, 5], axis=-1)
    if (
        follow.shape != prob.shape
        or follow.dtype.kind != "b"
        or read.shape != (*prob.shape, 2, 2, 3)
        or read.dtype.kind != "i"
        or not np.isin(read, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid frozen controls")
    return {
        "slope": slope,
        "prob": prob,
        "use": prob * 0.75 > 0.5,
        "follow": follow,
        "read": read,
    }


def rebuild(z):
    counts = np.zeros((2, 2), dtype=np.int64)
    language = np.empty((2, 2, 3, 4))
    for model, lang in np.ndindex(2, 2):
        used = z["use"][model, :, lang]
        follow = z["follow"][model, :, lang]
        counts[model, lang] = used.sum()
        if follow.sum() != 64 or np.any(used & ~follow):
            raise ValueError("Unexpected matched control set")
        points = np.zeros((3, 3), dtype=np.int64)
        for m, k, s, w in np.ndindex(2, 2, 2, 2):
            gold = 1 - 2 * (w if m == k else s)
            vote = z["read"][model, :, lang, m, k, s, w]
            copy = 1 - 2 * s
            actual = np.where(used[:, m, k, None], vote, copy)
            baseline = np.where(follow[:, m, k, None], vote, copy)
            choices = np.stack((actual, np.full_like(vote, copy), baseline), axis=-1)
            points += np.where(choices == 0, 1, 2 * (choices == gold)).sum(0)
        language[model, lang, :, :3] = points / 1024
        # Each followed request is retained with this same marginal probability.
        fraction = used.sum() / follow.sum()
        language[model, lang, :, 3] = (
            points[:, 1] + fraction * (points[:, 2] - points[:, 1])
        ) / 1024
    accuracy = language.mean(1)
    valid = np.empty((2, 3), dtype=bool)
    for m, r in np.ndindex(2, 3):
        use, copy, follow, random = accuracy[m, r]
        valid[m, r] = (
            use - copy >= 0.01 - 1e-12
            and use - random >= 0.01 - 1e-12
            and use > follow
            and np.all(language[m, :, r, 0] >= language[m, :, r, 1])
        )
    return {
        "accuracy": accuracy,
        "language": language,
        "counts": counts,
        "valid": valid,
    }


def verify(old, x, z, y):
    fresh = decisions(old, x)
    _check({k: z[k] for k in fresh}, fresh)
    result = rebuild(fresh)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoabstain_policy as p

    io, pins = p.io, p.PINS
    old = io.load(p.legacy.file(7478, "policy"), pins[7478])
    x = io.load(p.src.file(7506, "policy"), pins[7506])
    z = io.load(p.file(7518, "policy"), pins[7518])
    y = io.load(p.file(7519, "score"), pins[7519])
    return {
        "run": 7520,
        "registration": p.REG,
        "sources": [pins[n] for n in (7478, 7506, 7518, 7519)],
        "layout": "Refit each language slope from historical name logits. Recount half-points and the expected performance of equal-count thinning by language.",
    }, verify(old, x, z, y)


if __name__ == "__main__":
    import rtm_repair_memoabstain_policy as p

    p.io.save(p.file(7520, "verify"), *report())
