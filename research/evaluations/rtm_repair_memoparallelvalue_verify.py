"""R7929. Compare exact posterior losses and check the value of earlier audits."""

from itertools import product

import numpy as np
import rtm_repair_memoparalleldecay_verify as decay
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes


def _tickets(keep, early, late):
    best = np.minimum(early, late)
    call = best < keep
    # Two tickets make the strict skip rule and half-split exact.
    left = call * ((early < late).astype(int) + (early <= late))
    return np.stack((2 * (~call), left, 2 * call - left), -1)


def _policy():
    base = decay._policy()
    pairs = list(product(decay._GRID, repeat=2))
    prior = np.array(
        [[2 - s + 5 * s * (u == v) for u, v in pairs] for s in range(3)],
        dtype=object,
    )
    before = decay._histories(_RATES, 12, 12)
    after = decay._histories(pairs, 8, 4)
    # d and w are total likelihood weights for the original and recheck
    # histories. The corresponding first moments use rates in twentieths.
    d = before.sum(0)[:, None, None]
    e, f = (before.T @ np.array(_RATES)).T[:, :, None, None]
    w = prior @ after
    r = (prior * np.array(pairs)[:, 1]) @ after

    # Multiply each posterior loss by its history mass. All three losses
    # now have the same denominator, including the two uniform priors.
    keep = (17 * e + 70 * f) * w
    early = 17 * f * w + 70 * d * r
    late = 17 * e * w + 70 * d * r
    minimum = np.minimum(keep, np.minimum(early, late))
    denominator = 5 * 50 * 20**36 * 20 * 256
    optimum = np.asarray(minimum.sum((0, 2)) / denominator, dtype=float)

    tickets = _tickets(keep, early, late).swapaxes(1, 2)
    selected = (before @ tickets.reshape(169, -1)).reshape(5, 45, 9)
    counts = (after @ selected).reshape(5, 25, 3, 3)
    mass = 2 * 20**36
    if not np.all(counts.sum(-1) == mass):
        raise ValueError("Incomplete posterior action probabilities")
    action = np.zeros((5, 25, 5, 3, 2))
    action[:, :, :3, [0, 1, 2], [0, 1, 0]] = np.asarray(counts / mass, dtype=float)
    action[:, :, 3:] = base["action"][:, :, 1:3]
    policy = {k: base[k] for k in ("cost", "rates", "old", "current")}
    policy.update(
        prior=np.asarray(prior / 50, dtype=float),
        paired=np.asarray(np.concatenate((e, f), -1) / (20 * d), dtype=float).reshape(
            13, 13, 2
        ),
        estimate=np.asarray(r / (20 * w), dtype=float).reshape(3, 9, 5),
        action=action,
    )
    return policy, optimum, tickets


def _scores(z, policy, optimum):
    votes = _votes(z["vote"], (2, 64, 2, 2, 2, 19))[..., 3]
    a, b = policy["rates"].T[:, :, None, None]
    current = policy["current"][:, None]
    keep, early, late = (
        policy["action"][..., i, j] for i, j in ((0, 0), (1, 1), (2, 0))
    )

    def average(x):
        return policy["prior"] @ x.mean(0)

    # Compute the error rate of each retained position under the true prior.
    left = average((keep + late) * a + early * b)
    right = average(keep * b + (early + late) * current)
    loss = (17 * left + 70 * right) / 256
    np.testing.assert_allclose(loss.diagonal(), optimum, atol=1e-12, rtol=0)
    loss[np.arange(3), np.arange(3)] = optimum
    # With equal truth probabilities the signed mass difference of agreeing
    # observations is 1-left-right, and that of disagreements is right-left.
    table = votes.reshape(2, 16, 4, 2, 2, 2).mean((2, 3))
    agree = table[:, :, 0, 0] - table[:, :, 1, 1]
    differ = table[:, :, 0, 1] - table[:, :, 1, 0]
    groups = (
        0.5
        + (
            agree[:, :, None, None] * (1 - left - right)
            + differ[:, :, None, None] * (right - left)
        )
        / 4
    )
    return {
        "groups": groups,
        "summary": groups.mean(1),
        "loss": loss,
        "excess": loss - optimum[:, None],
        "value": loss[:, 0] - optimum,
        "calls": average(early + late),
    }


def verify(z, x, y):
    policy, optimum, _ = _policy()
    _check({k: x[k] for k in policy}, policy)
    result = _scores(z, policy, optimum)
    if "groups" not in y:
        del result["groups"]
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoparallelvalue_policy as p

    io, PINS, src = p.io, p.PINS, p.src
    sources = (7903, 7927, 7928)
    paths = (src.file(7903, "policy"), p.DEST, p.file(7928, "score"))
    result = verify(
        *(io.load(path, PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7929,
        "registration": p.REG,
        "sources": [PINS[n] for n in sources],
        "layout": "Count posterior decisions in integer units and sum minimum losses over all audit histories. Check actual expected accuracy using signed vote contrasts for reader 3.",
    }
    if save:
        io.save(p.file(7929, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
