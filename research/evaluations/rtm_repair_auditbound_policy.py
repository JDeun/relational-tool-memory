"""R7426. Protect each reliability world at every common copy rate."""

from math import comb

import numpy as np
import rtm_repair_conflictaudit_policy as old
from rtm_repair_forwardrisk_lp import solve

io, PINS = old.io, old.PINS
REG = "3b4b63f69a948193c8e0c148ffc5ca37df7d346d"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-auditbound-{label}.json"


DEST = file(7426, "policy")


def mix(c):
    return np.stack([old.binom(3, j, np.asarray(c)) for j in range(4)], -1)


def bounds(f):
    # Conditional count law given j copies among three. The copy count is not a decision input.
    rows = np.array([(m, u, v) for m in range(4) for u, v in np.ndindex(m + 1, 4 - m)])
    family = np.zeros((2, 4))
    for d in range(15):
        prob = old.binom(14, d, 0.365)
        family[0, min(d, 3)] += prob
        family[1, max(d - 11, min(d, 2))] += prob
    channel = f["conditional"][0]
    law = np.zeros((2, 2, 4, len(rows)))
    for ix, (m, u, v) in enumerate(rows):
        for j in range(4):
            for l in range(max(0, j + m - 3), min(j, m) + 1):
                # l copied conflicts disagree with H, j-l copied agreements all match.
                if u > m - l or v < j - l:
                    continue
                placement = comb(m, l) * comb(3 - m, j - l) / comb(3, j)
                c = old.binom(m - l, u, channel[0])
                a = old.binom(3 - m - j + l, v - j + l, channel[1])
                law[:, :, j, ix] += placement * family[:, m, None] * c * a
    np.testing.assert_allclose(law.sum(-1), 1, atol=1e-12, rtol=0)
    return rows, law


def problem(law):
    # P(keep H) = 1/2 + x+ - x- with x+, x- in [0, 1/2].
    delta = law * np.array([0.30, -0.30])[:, None, None]
    signed = np.concatenate([delta, -delta], -1)
    objective = signed.mean(0).T @ mix(np.arange(5) / 4).mean(0)
    a = np.vstack([-signed.reshape(8, 40), np.eye(40)])
    b = np.r_[np.full(8, 0.005), np.full(40, 0.5)]
    return objective, a, b


def train(law):
    c, a, b = problem(law)
    x, y = solve(c, a, b)
    controlled = np.clip(0.5 + x[:20] - x[20:], 0, 1)
    free = 0.5 + 0.5 * np.where(abs(c[:20]) > 1e-13, np.sign(c[:20]), 0)
    return np.stack([controlled, free]), x, y


def report():
    rows, law = bounds(io.load(old.DEST, PINS[7417]))
    z = [train(x) for x in law]
    policy, x, y = map(np.stack, zip(*z, strict=True))
    return {
        "run": 7426,
        "registration": REG,
        "sources": [PINS[7417]],
        "layout": "Conditional law by allocation (target three or two conflicts), world, exact copies among three and observation (m,u,v). First decision table per allocation enforces 79.5% conditional floor, second optimizes the training mixture without constraints.",
    }, {"states": rows, "law": law, "policy": policy, "primal": x, "dual": y}


if __name__ == "__main__":
    io.save(DEST, *report())
