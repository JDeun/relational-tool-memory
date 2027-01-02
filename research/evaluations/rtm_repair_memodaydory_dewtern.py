"""Temporarily setting the local cause to zero still leaves the shared cause visible."""

import json
from itertools import product

import rtm_repair_memodaydory_thornowl as a

Q = a.Q
P = (Q(1, 10), Q(1, 4), Q(1, 2), Q(3, 4))


def solve(params):
    p = a.policies(params, "ABR")
    assert len(p) == 18
    plain = a.policies(params)
    assert all(p[k] == v for k, v in plain.items())

    def best(bank, k):
        return max(v[k] for v in bank.values())

    b = [best(plain, k) for k in range(2)]
    d = [best(p, k) for k in range(2)]
    winners = [[name for name, v in p.items() if v[k] == d[k]] for k in range(2)]
    g, u, v = params
    prob = g / (g + (1 - g) * u * v)
    prior = max(prob, 1 - prob)
    after = (max(4 * prob, 1 - prob) + max(prob, 4 * (1 - prob))) / 5
    assert after >= prior and (after > prior) == (Q(1, 5) < prob < Q(4, 5))
    return {
        "params": params,
        "without": b,
        "with_reset": d,
        "optimal": winners,
        "conflict": not set(winners[0]).intersection(winners[1]),
        "given_both": [prob, prior, after],
    }


def study():
    return [solve(k) for k in (*a.CASES, *product(P, repeat=3))]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
