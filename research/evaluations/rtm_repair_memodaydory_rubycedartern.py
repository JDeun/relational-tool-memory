import json

import rtm_repair_memodaydory_coastlilacauk as baseline

SEEDS = range(406301001, 406301009)


def brier(pair):
    """Reduction in the binary Brier risk before seeing the actual reply."""
    x, y = pair.sum(1)
    if x * y <= 0:
        return 0.0
    reduction = 2 * x * y * (pair[0, 1] / x - pair[1, 1] / y) ** 2
    baseline = (pair.sum(0) ** 2).sum()
    alternative = sum((p**2).sum() / p.sum() for p in pair)
    assert abs(reduction - (alternative - baseline)) < 1.0e-10
    return float(reduction)


class Future:
    name = "bit_brier"

    def scores(self, current, forecast):
        return [brier(p) for p in forecast]


def study(seeds):
    return baseline.study(seeds, Future())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
