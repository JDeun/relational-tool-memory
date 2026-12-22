"""R7794. Independent cross-domain fits and intent score checks."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memointent_verify import _numeric, _sign


def _fit(train, held):
    """Train by augmented least squares with no intercept and penalty four."""
    n = train.shape[1]
    rms = np.linalg.norm(train, axis=0) / np.sqrt(len(train))
    rms[rms == 0] = 1.0
    design = np.vstack((np.tanh(train / rms), 2.0 * np.eye(n)))
    target = np.concatenate((np.tile((1.0, -1.0), len(train) // 2), np.zeros(n)))
    coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != n:
        raise ValueError("Rank loss despite ridge penalty")
    return np.tanh(held / rms) @ coef


def _predict(margins):
    x = _numeric(margins, (2, 64, 2, 2, 11)).reshape(2, 2, 128, 11)
    result = np.empty((2, 2, 128, 6))
    result[..., 4:] = x[..., :2]
    for model, held in np.ndindex(2, 2):
        for method, extra in enumerate(((0,), (1,), (), (0, 1))):
            columns = (3, 4, 5, 6, 7) + extra
            train = x[model, 1 - held][:, columns]
            test = x[model, held][:, columns]
            result[model, held, :, method] = _fit(train, test)
    return result.reshape(2, 64, 2, 2, 6)


def _recount(vote):
    # Pair each request only with its own target. The integer total awards
    # a single point for a tie, two for a correct selection.
    points = 1 + vote.astype(int)
    points[:, :, :, 1] = 2 - points[:, :, :, 1]
    by_item = points.sum((2, 3))
    return {
        "groups": by_item.reshape(2, 16, 4, 6).sum(2) / 32,
        "overall": by_item.sum(1) / 512,
        "language": points.sum((1, 3)) / 256,
        "domain": by_item.reshape(2, 2, 32, 6).sum(2) / 256,
    }


def verify(x, z, y):
    margins = _predict(x["margins"])
    vote = _sign(margins)
    _check(
        {"margins": z["margins"], "vote": z["vote"]}, {"margins": margins, "vote": vote}
    )
    scores = _recount(vote)
    _check({k: y[k] for k in scores}, scores)
    return scores


def report(*, save=False):
    import rtm_repair_memointent_data as src
    import rtm_repair_memointentmix_policy as p

    sources = (7789, 7792, 7793)
    x = p.io.load(src.file(7789, "policy"), p.PINS[7789])
    z = p.io.load(p.file(7792, "policy"), p.PINS[7792])
    y = p.io.load(p.file(7793, "score"), p.PINS[7793])
    result = verify(x, z, y)
    metadata = {
        "run": 7794,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Refit each direction with 128 training rows and augmented least squares. Verify six margins and decisions, then recount by family, language and domain.",
    }
    if save:
        p.io.save(p.file(7794, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
