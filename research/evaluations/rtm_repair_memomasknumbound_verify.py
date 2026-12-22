"""R7917. Bound what any selector of already measured decisions can achieve."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memowhichside_verify import _votes


def _enumerate(z):
    votes = _votes(z["vote"], (2, 64, 2, 2, 2, 19))
    gap = np.empty((2, 64, 2, 2, 2, 2, 2), dtype=np.int8)
    best = np.zeros((2, 64, 2, 3, 2), dtype=np.int8)
    families = np.zeros((2, 3, 2), dtype=int)
    # Total credit in half-points for each displayed decision under each
    # possible truth. Zero in best permits declining any unfavorable pair.
    credit = {-1: (0, 2), 0: (1, 1), 1: (2, 0)}
    for model, control in np.ndindex(2, 2):
        active = [set(), set(), set()]
        for tool, order, early, recent in np.ndindex(64, 2, 2, 2):
            row = votes[model, tool, order, early, recent]
            for mode, baseline in enumerate((4 + control, 8 + control)):
                internal = credit[row[mode]]
                other = credit[row[baseline]]
                gap[model, tool, order, early, recent, mode, control] = (
                    internal[0] - other[0]
                )
                # In the union the comparison still shares both the input
                # and the choice of masked or full features within a pair.
                for allowed in (mode, 2):
                    if internal != other:
                        active[allowed].add(tool // 4)
                    for truth in (0, 1):
                        index = (model, tool, truth, allowed, control)
                        best[index] = max(best[index], internal[truth] - other[truth])
        for allowed, indices in enumerate(active):
            families[model, allowed, control] = len(indices)
    return gap, best, families


def _bounds(best, families):
    ceiling = best.sum((1, 2)) / 256
    # Signs on inactive families do not affect the test statistic. A
    # two-sided test includes each extremal assignment and its negation.
    floor = np.empty_like(ceiling)
    for idx, m in np.ndenumerate(families):
        choices = 1 << int(m)
        floor[idx] = min(2, choices) / choices
    excluded = (ceiling < 0.02) | (floor > 0.05)
    return {
        "best": best,
        "ceiling": ceiling,
        "families": families,
        "floor": floor,
        "excluded": excluded,
    }


def verify(z, x, y):
    gap, best, families = _enumerate(z)
    _check({"gap": x["gap"]}, {"gap": gap})
    result = _bounds(best, families)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memomasknumbound_policy as p

    sources = (7903, 7915, 7916)
    paths = (p.src.file(7903, "policy"), p.DEST, p.file(7916, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7917,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Enumerate matched decision pairs for both possible truths with abstention. Count distinct active families and complementary sign assignments to bound the attainable gain and two-sided p-value.",
    }
    if save:
        p.io.save(p.file(7917, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
