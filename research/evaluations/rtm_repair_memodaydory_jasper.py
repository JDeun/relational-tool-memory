"""JASPER. When is it worth buying event evidence after seeing a repeat?"""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_alhena as a

USES = {"now": 256, "next": 1024}
DEVICES = ("fresh", "original")
ERRORS = (Q(0), Q(1, 16), Q(1, 4), Q(1, 2))
MISSING = (Q(0), Q(1, 4))
COSTS = (Q(0), Q(1, 32), Q(1, 8), Q(1, 2))
PRIOR = (Q(1), Q(1))
SLOTS = ((0,), (1, 2), (3, 4))


class Leaf(NamedTuple):
    index: int
    weight: tuple
    when: str
    belief: Q


def marks(e, m):
    correct = (1 - e) * (1 - m)
    wrong = e * (1 - m)
    return tuple(
        pair for pair in ((correct, wrong), (wrong, correct), (m, m)) if sum(pair)
    )


def combined(laws, i, weight):
    p, q = laws[0][i], laws[1][i]
    return tuple(weight[0] * x + weight[1] * y for x, y in zip(p, q, strict=True))


def answer(laws, i, weight):
    u, d = combined(laws, i, weight)
    return u / (u + d)


def terminal(laws, i, weight, when):
    return Leaf(i, weight, when, answer(laws, i, weight))


def net(book, laws, leaves, n, c):
    result = 0
    for leaf in leaves:
        u, d = combined(laws, leaf.index, leaf.weight)
        row = book.raw(leaf.belief)
        fee = int(leaf.index % 5 != 0) + c * int(leaf.when != "none")
        result += n * (u * row[3] + d * row[7]) - fee * book.mass * (u + d)
    return result


def plan(book, laws, n, e, m, c, make=terminal):
    def best(choices):
        return max(choices, key=lambda leaves: net(book, laws, leaves, n, c))

    cases = marks(e, m)
    out = {key: [] for key in ("skip", "blind", "early", "late", "both")}
    for i in range(0, 40, 5):

        def paths(w, kind, i=i):
            return [[make(laws, i + j, w, kind) for j in slots] for slots in SLOTS]

        plain = paths(PRIOR, "none")
        early = [leaf for w in cases for leaf in best(paths(w, "pre"))]
        late = []
        for group in plain[1:]:
            route = []
            for leaf in group:
                read = [make(laws, leaf.index, w, "post") for w in cases]
                route.extend(best(([leaf], read)))
            late.append(route)
        for name, options in (
            ("skip", plain[:1]),
            ("blind", plain),
            ("early", plain + [early]),
            ("late", plain + late),
            ("both", plain + late + [early]),
        ):
            out[name].extend(best(options))
    return out


def report(book, laws, leaves, n, c):
    result = {}
    for j, key in enumerate(DEVICES):
        mass = hit = value = cause = pre = post = seven = eight = 0
        for leaf in leaves:
            u, d = laws[j][leaf.index]
            w = leaf.weight[j]
            size = w * (u + d)
            mass += size
            pre += size * (leaf.when == "pre")
            post += size * (leaf.when == "post")
            seven += size * (leaf.index % 5 in (1, 2))
            eight += size * (leaf.index % 5 in (3, 4))
            row = book.raw(leaf.belief)
            hit += w * (u * row[0] + d * row[4])
            value += w * (u * row[3] + d * row[7])
            cause += w * (u if leaf.belief >= Q(1, 2) else d)
        if mass != sum(map(sum, laws[j][::5])):
            raise ArithmeticError("probability mass")
        scale = 128 * book.mass * mass
        cost = (seven + eight + c * (pre + post)) / (128 * n * mass)
        result[key] = {
            "net": value / scale - cost,
            "F": hit / scale,
            "cause": cause / mass,
            "pre": pre / mass,
            "post": post / mass,
            "seven": seven / mass,
            "eight": eight / mass,
            "probe": (seven + eight) / mass,
            "cost_mu": 10**6 * cost,
        }
    result["avg"] = {
        k: (result["fresh"][k] + result["original"][k]) / 2 for k in result["fresh"]
    }
    return result


def study():
    book = a.z.compile_book()
    worlds = a.laws()
    output = []
    for (h, n), e, m, c in product(USES.items(), ERRORS, MISSING, COSTS):
        laws = [worlds[name][h] for name in DEVICES]
        plans = plan(book, laws, n, e, m, c)
        stats = {k: report(book, laws, v, n, c) for k, v in plans.items()}
        for entry in stats.values():
            for j in entry:
                entry[j]["gain_mu"] = 10**6 * (
                    entry[j]["net"] - stats["skip"][j]["net"]
                )
        diff = stats["both"]["avg"]["net"] - stats["early"]["avg"]["net"]
        if diff < 0 or stats["both"]["avg"]["net"] != max(
            v["avg"]["net"] for v in stats.values()
        ):
            raise ArithmeticError("nested action set")
        output.append(
            {
                "h": h,
                "e": str(e),
                "m": str(m),
                "c": str(c),
                "stats": stats,
                "over_early_mu": 10**6 * diff,
            }
        )
    return output


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
