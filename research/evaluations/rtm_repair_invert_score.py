"""R6181. Exact mixtures for normal and unobservably reversed report conventions."""

from math import comb

import numpy as np
import rtm_repair_invert_actions as actions
import rtm_repair_triplet_score as source

policy = actions.policy
io = policy.io
PINS = policy.PINS
DEST = policy.data.file(6181, "invert-score")
METRICS = ("failure", "buy", "cost", "wrongDirection")


def terminal(pre, p, b, w):
    # The entire visible case is unchanged. Only the first-field target flips.
    receipts = b[pre + "_text"][b[pre + "_final"]]
    fail = np.einsum("naij,nij->na", receipts != "", w)
    known = np.stack([fail, (w.sum((1, 2))[:, None] * [0, 0, 1])], -1)
    first = p[pre + "_initial"]
    # Only read a purchased response during the mandatory prefix.
    matched = first[..., None, None] == (b[pre + "_seen"][:, 2] > 0)
    rate = np.einsum("...nij,nij->...", matched, w)
    return known, rate


def apply(plan, known):
    # Scatter-free integration over all visible rows for each possible count.
    return np.stack(
        [known[np.arange(len(known)), sel].sum(-2) for sel in np.moveaxis(plan, -1, 0)],
        -2,
    )


def integrate(pre, p, b, s, reverse, n):
    w = s[pre + "_weight"] / 3
    if reverse:
        w = w[:, ::-1]
    known, match = terminal(pre, p, b, w)
    k = np.arange(n + 1)
    mass = (
        np.array([comb(n, j) for j in k])
        * match[..., None] ** k
        * (1 - match[..., None]) ** (n - k)
    )
    np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-12)
    prefix = known[:, 2].sum(0)
    suffix = apply(p[pre + str(n)], known)
    avg = (
        n * prefix + (policy.BLOCK - n) * (suffix * mass[..., None]).sum(-2)
    ) / policy.BLOCK
    wrong = (mass * ((p[f"w{n}"] >= 0.5) == reverse)).sum(-1)
    total = np.concatenate(
        [avg, (avg[..., 0] + 0.04 * avg[..., 1])[..., None], wrong[..., None]], -1
    )
    return total, match, mass, suffix, known


def report():
    p, b, s = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6179, policy), (6180, actions), (6175, source))
    ]
    out = {}
    values = []
    for n in policy.PREFIX:
        rows = []
        for pre in policy.base.COHORTS:
            pair = []
            for rev in (0, 1):
                total, match, mass, suffix, known = integrate(pre, p, b, s, rev, n)
                pair.append(total)
                key = pre + str(rev)
                out[key + "match"] = match
                out[key + "mass" + str(n)] = mass
                out[key + "suffix" + str(n)] = suffix
                out[key + "ignore"] = apply(p[pre + "_ignore"][..., None], known)[
                    ..., 0, :
                ]
            rows.append(pair)
        values.append(rows)
    values = np.array(values)
    if values.shape != (3, 2, 2, 2, 2, 6, 4):
        raise ValueError("Unexpected dimensions")
    return {
        "run": 6181,
        "registration": policy.REG,
        "sources": [PINS[n] for n in (6179, 6180, 6175)],
        "metrics": METRICS,
        "prefix": policy.PREFIX,
        "readers": policy.READERS,
        "layout": "Prefix length, paths, orientation (normal/reverse), seed, model, reader, metric. Orientation estimated solely from actual paid report agreement. False orientation includes ties assigned to normal. Suffix and ignore report failure and purchase fraction.",
    }, {**out, "value": values, "avg": values.mean(2), "floor": s["floor"]}


if __name__ == "__main__":
    io.save(DEST, *report())
