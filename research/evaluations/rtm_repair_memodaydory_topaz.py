"""TOPAZ. Decide when to ask again without double counting copied signs."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_alhena as a

# State entries are ordered as independent L=0,1 and copied L=0,1.
PRIORS = {"mixed": (1, 1, 1, 1), "independent": (1, 1, 0, 0), "copied": (0, 0, 1, 1)}
SCALE = 64**3


def likelihood(error, missing, zeros, ones, blank):
    seen = zeros + ones
    common = missing**blank * (1 - missing) ** seen
    weights = []
    for copied in (False, True):
        for wrong, right in ((ones, zeros), (zeros, ones)):
            if copied:
                correctness = (
                    0
                    if zeros * ones
                    else error ** int(wrong > 0) * (1 - error) ** int(right > 0)
                )
            else:
                correctness = error**wrong * (1 - error) ** right
            val = SCALE * common * correctness
            if int(val) != val:
                raise ArithmeticError("weight denominator")
            weights.append(int(val))
    return tuple(weights)


def plus(rows):
    return tuple(
        tuple(map(sum, zip(*world, strict=True))) for world in zip(*rows, strict=True)
    )


def purchase(scores, field, fee):
    result = []
    for row in scores:
        x = list(row)
        x[field] += x[0]
        x[2] -= fee * x[0]
        result.append(tuple(x))
    return tuple(result)


def choose(options, prior):
    def value(plan):
        return sum(row[2] * w for row, w in zip(plan, prior, strict=True))

    return max(options, key=value)


def solve(book, laws, n, e, m, c):
    marker = c.numerator * book.mass
    fee = c.denominator * book.mass
    scale = c.denominator * n

    @cache
    def weights(z, o, b):
        return likelihood(e, m, z, o, b)

    @cache
    def leaf(i, z, o, b, prior):
        w = weights(z, o, b)
        actual = [tuple(x * w[k] for x in laws[k % 2][i]) for k in range(4)]
        u, d = (
            sum(x * p for x, p in zip(row, prior, strict=True))
            for row in zip(*actual, strict=True)
        )
        raw = book.raw(Q(u, u + d) if u + d else Q(1, 2))
        return tuple(
            (
                x + y,
                x * raw[0] + y * raw[4],
                scale * (x * raw[3] + y * raw[7]),
                0,
                0,
                0,
                0,
            )
            for x, y in actual
        )

    @cache
    def go(i, z, o, b, left, prior):
        choices = [leaf(i, z, o, b, prior)]
        if i % 5 == 0:
            for j in (1, 3):
                pair = plus([go(i + k, z, o, b, left, prior) for k in (j, j + 1)])
                pair = purchase(pair, 5, fee)
                choices.append(purchase(pair, 6, 0) if j == 1 else pair)
        if left:
            branches = [(z + 1, o, b), (z, o + 1, b)]
            if m:
                branches.append((z, o, b + 1))
            extra = plus([go(i, *state, left - 1, prior) for state in branches])
            choices.append(purchase(extra, 3 if i % 5 == 0 else 4, marker))
        if any([t[0] for t in path] != [t[0] for t in choices[0]] for path in choices):
            raise ArithmeticError("nonconserving tree")
        return choose(choices, prior)

    def summary(plan):
        result = {}
        for name, rows in (
            ("I", plan[:2]),
            ("C", plan[2:]),
            ("mix", plan),
            ("fresh", plan[::2]),
            ("original", plan[1::2]),
        ):
            mass, f, net, pre, post, probe, seven = map(sum, zip(*rows, strict=True))
            assert mass == len(rows) * a.TOTAL * SCALE
            result[name] = {
                "F": Q(f, mass * 128 * book.mass),
                "net": Q(net, 128 * fee * mass * n),
                "pre": Q(pre, mass),
                "post": Q(post, mass),
                "probe": Q(probe, mass),
                "seven": Q(seven, mass),
            }
        return result

    result = []
    for left in range(4):
        plans = {
            key: plus([go(i, 0, 0, 0, left, prior) for i in range(0, 40, 5)])
            for key, prior in PRIORS.items()
        }
        informed = plans["independent"][:2] + plans["copied"][2:]
        data = {
            key: summary(plan)
            for key, plan in {**plans, "known": informed}.items()
            if key != "copied"
        }
        if (
            not data["known"]["mix"]["net"]
            >= data["mixed"]["mix"]["net"]
            >= data["independent"]["mix"]["net"]
        ):
            raise ArithmeticError("perfect information upper bound")
        if left and result[-1]["mixed"]["mix"]["net"] > data["mixed"]["mix"]["net"]:
            raise ArithmeticError("lost option value")
        result.append(data)
    go.cache_clear()
    leaf.cache_clear()
    return result


def study():
    laws = a.laws()
    book = a.z.compile_book()
    out = []
    for (h, n), e, m, c in product(
        (("now", 256), ("next", 1024)),
        (Q(1, 16), Q(1, 4)),
        (Q(0), Q(1, 4)),
        (Q(1, 32), Q(1, 8)),
    ):
        tables = [laws[t][h] for t in ("fresh", "original")]
        data = solve(book, tables, n, e, m, c)
        base = a._score(book, tables[0], 0)["net"]
        for configs in data:
            for plan in configs.values():
                for stats in plan.values():
                    stats["gain_mu"] = 10**6 * (stats["net"] - base)
        out.append({"h": h, "e": str(e), "m": str(m), "c": str(c), "plans": data})
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
