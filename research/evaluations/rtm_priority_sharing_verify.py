"""Replay R5887–5901 and independently integrate the partial-sharing intervention law."""

import json
from math import comb

import numpy as np
import rtm_priority_sharing_score as shared
import rtm_priority_verify as initial

plan = shared.plan
pins = initial.pin
io = shared.io


def integrate(p, grid, mask, y):
    """Condition explicitly on the actual regime, not an inferred posterior.

    Integrate by the number of confirmations using a binomial law. The
    production scorer instead sums ordered histories and uses their masses.
    """
    # Both assignments generate 182/400 alerts, with 11 or 171 due to code.
    freq = grid.sum(-1)
    w = (182 / 400) ** freq * (218 / 400) ** (12 - freq)
    high, low = 171 / 182, 11 / 182
    quiet = 9 / 218

    def risk(code_prob, estimated):
        pred = p + (1 - 2 * p) * estimated
        return (
            (1 - code_prob) * (pred - y) ** 2 + code_prob * (pred - (1 - y)) ** 2
        ).mean(-1)

    local = risk(quiet, quiet)
    done = ((p - y) ** 2).mean(-1) + 0.01
    expected = np.zeros((4, 3, 3, 12))
    for limit in range(4):
        paid = mask[limit]
        amount = paid.sum(-1)
        expected[limit] = local * (w @ (~grid)) + done * (w @ paid)
        for n in range(limit + 1):
            omitted = (w * (amount == n)) @ (grid & ~paid)
            for k in range(n + 1):
                a = low**k * high ** (n - k)
                b = high**k * low ** (n - k)
                # Distribution of an unobserved alert under each of three policies.
                pred = (
                    0.5,
                    (a * low + b * high) / (a + b),
                    (a * low + b * high + 0.5**n) / (a + b + 2 * 0.5**n),
                )
                for truth_prior, r in enumerate((0.0, 0.5, 1.0)):
                    for prob, probability in (
                        (0.5, (1 - r) * 0.5**n),
                        (low, r * a / 2),
                        (high, r * b / 2),
                    ):
                        weight = probability * comb(n, k) * omitted
                        for rule, q in enumerate(pred):
                            expected[limit, truth_prior, rule] += weight * risk(prob, q)
    return expected


def main():
    initial.main()
    results = []
    for n, module in ((5899, plan.state), (5900, plan), (5901, shared)):
        meta, raw = module.report()
        initial.replay.compare(module.DEST, pins[n], raw)
        doc = json.loads(module.DEST.read_text())
        for k, val in meta.items():
            if json.loads(json.dumps(val)) != doc[k]:
                raise ValueError(f"Changed metadata {n} {k}")
        results.append(raw)
    env, fixed, scored = results
    y = scored["truth"][0, 0].reshape(12, 4)
    for i, j in np.ndindex(2, 5):
        independent = integrate(
            fixed["p"][i, j], env["grid"].astype(bool), fixed["mask"][i, j], y
        )
        np.testing.assert_allclose(
            independent, scored["tool"][i, j], atol=1e-12, rtol=0
        )
    print(
        "Verified fourteen archives and independently recomputed all 4,320 tool risks."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
