"""Select the cell expected to reduce squared error over the four archive positions."""

import json

import rtm_repair_memodaydory_cedarplainpitta as exp

SEEDS = range(376301001, 376301009)


def marg(v):
    return v[1] + v[2:]


class Location:
    name = "location"

    def score(self, q, pair, answers):
        # Weighted posterior displacement. A zero-probability reply contributes zero.
        mean = marg(q)
        total = 0.0
        for x in pair:
            p = x.sum()
            if p > 0:
                diff = marg(x / p) - mean
                total += p * float(diff @ diff)
        y, n = pair
        a, b = y.sum(), n.sum()
        delta = b * marg(y) - a * marg(n)
        closed = float(delta @ delta) / (a * b) if a * b > 0 else 0.0
        assert abs(total - closed) < 1.0e-10 and 0 <= total <= 1 + exp.EPS
        return total


def study(seeds):
    return exp.study(seeds, Location())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
