"""Match a selective shared check to a reliability estimate learned from eight events."""

import numpy as np
import rtm_failure_log_kernel as kern
import rtm_failure_log_selective as base
import rtm_regex_adaptive as cause


def policy(prior, z, r):
    prior, z, r = map(np.asarray, (prior, z, r))
    if (
        z.ndim != 2
        or z.shape[1] != 8
        or prior.shape != (*z.shape, 3)
        or r.shape != (len(z),)
        or not ((r > 0) & (r < 1)).all()
        or not np.isin(z, [0, 1]).all()
        or not (prior > 0).all()
        or not np.allclose(prior.sum(-1), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid priors, logs or reliability")
    like = np.where(
        z[..., None] == cause.PAIRS[:, 0], r[:, None, None], 1 - r[:, None, None]
    )
    yes, no = prior * like, prior * (1 - like)
    pos, neg = yes.sum(-1), no.sum(-1)
    yes /= pos[..., None]
    no /= neg[..., None]
    odds = (np.log(pos) - np.log(neg)).sum(-1)
    post = np.exp(-np.logaddexp(0.0, -odds))
    mixed = post[:, None, None] * yes + (1 - post)[:, None, None] * no
    skip = base.best(mixed)
    checked = post * base.best(yes) + (1 - post) * base.best(no) + cause.FEE / 8
    return {
        "posterior": post,
        "pay": checked < skip,
        "skipRisk": skip,
        "checkRisk": checked,
        "mixed": mixed,
        "yes": yes,
        "no": no,
    }


def plan(public, table):
    prior = cause.prior(public["history"].reshape(-1, 12)).reshape(-1, 8, 3)

    def from_flags(flags):
        return table[:, public["tool"], kern.encode(flags)]

    flags = public["flags"].copy()
    p = from_flags(flags)
    flags[:, -1] ^= True
    damaged = from_flags(flags)
    flags[:, -1] = public["flags"][:, -1]
    repaired = from_flags(flags)
    np.testing.assert_array_equal(p, repaired)
    keys = ("pay", "posterior", "skipRisk", "checkRisk")

    def evaluate(row):
        v = policy(prior, public["log"], row)
        return tuple(v[k] for k in keys)

    output = {
        k: np.stack(v)
        for k, v in zip(
            keys, zip(*(evaluate(row) for row in p), strict=True), strict=True
        )
    }
    for j, row in enumerate(repaired):
        for key, v in zip(keys, evaluate(row), strict=True):
            np.testing.assert_array_equal(output[key][j], v)
    return {**output, "reliability": p, "damaged": damaged, "restored": repaired}
