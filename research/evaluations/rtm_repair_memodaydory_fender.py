"""FENDER. Exact learning of latent dependence from unlabelled tools."""

import json
from fractions import Fraction as F
from math import comb

# World labels are 4*lambda. Errors in each row have order 00,01,10,11
# and denominator 25. Rows are low-independent, low-copy, high-independent,
# high-copy. Error pairs are independent only conditional on this row.
WORLD = (-3, 0, 3)
ERROR = ((16, 4, 4, 1), (20, 0, 0, 5), (9, 6, 6, 4), (15, 0, 0, 10))
CELLS = range(4)
DEN = 16 * 25 * 25
COST = F(1, 200)
SIZES = (0, 1, 4, 16, 64, 256)


def paired(j):
    """Joint error/probe counts in a fresh tool. The first pair is unobserved."""
    weights = (4 + j, 4 - j, 4 - j, 4 + j)
    return tuple(
        tuple(
            sum(w * row[e] * row[z] for w, row in zip(weights, ERROR, strict=True))
            for z in CELLS
        )
        for e in CELLS
    )


JOINT = tuple(paired(j) for j in WORLD)


def categories(joint):
    """Earlier independent tool, counts for 00, unequal, 11 out of 200."""
    m = tuple(map(sum, joint))
    assert m[1] == m[2] and sum(m) == DEN
    assert all(x % (DEN // 200) == 0 for x in m)
    return tuple(x // (DEN // 200) for x in (m[0], m[1] + m[2], m[3]))


HISTORY = tuple(categories(t) for t in JOINT)


def margins(joint, uv, xor=False):
    """Positive minus negative counts for each probe, given observation uv.

    Uniform latent bits make the observation uniform even conditional on
    the hidden tool. For error e the clean input is uv XOR e.
    """
    out = [0] * 4
    for e, row in enumerate(joint):
        xy = uv ^ e
        positive = xy in (1, 2) if xor else xy != 0
        for z, n in enumerate(row):
            out[z] += n if positive else -n
    return tuple(out)


# At each vertex test the decisions which remain invariant under all mixtures.
AT_ZERO = tuple(margins(t, 0) for t in JOINT)


def check_vertices():
    for t in JOINT:
        for uv in CELLS:
            assert all((x >= 0) == (uv in (1, 2)) for x in margins(t, uv, xor=True))
            m = margins(t, uv)
            if uv:
                assert all(x >= 0 for x in m)
            else:
                assert sum(m) < 0 and m[0] < 0 and m[3] < 0 and m[1] == m[2]


def mean_lambda(weights):
    return F(3 * (weights[2] - weights[0]), 4 * sum(weights))


def mode_index(weights):
    return max((1, 0, 2), key=weights.__getitem__)


def ask(weights):
    """Compare both optimal OR actions at every probe outcome at uv=00."""
    delta = [
        sum(w * m[z] for w, m in zip(weights, AT_ZERO, strict=True)) for z in CELLS
    ]
    improvement = sum(max(x, 0) for x in delta) - max(sum(delta), 0)
    use = improvement * COST.denominator > COST.numerator * DEN * sum(weights)
    # Independent analytic check. Probe ties retain the unqueried tree.
    assert use == (210 * (weights[2] - weights[0]) < 31 * sum(weights))
    if use:
        assert tuple(x >= 0 for x in delta) == (False, True, True, False)
    return use


def likelihood(counts):
    """One ordering. Multinomial factor cancels in the posterior."""
    a, d, b = counts
    return tuple(u**a * v**d * w**b for u, v, w in HISTORY)


def allocation(n):
    """Count histories choosing the probe tree in each world. Scale 200**n."""
    den = 200**n
    oracle = tuple(ask(tuple(int(k == i) for k in range(3))) for i in range(3))
    chosen = {
        key: [0] * 3 for key in ("pairMean", "pairMode", "disagreeMean", "disagreeMode")
    }
    chosen["independent"] = [den * oracle[1]] * 3
    chosen["oracle"] = [den * x for x in oracle]
    table = tuple(
        tuple(tuple(x**k for k in range(n + 1)) for x in (u, v, w, u + w))
        for u, v, w in HISTORY
    )
    mass = [0] * 3
    for d in range(n + 1):
        outer = comb(n, d)
        reduced = tuple(v[d] * s[n - d] for _, v, _, s in table)
        red_mean, red_mode = ask(reduced), oracle[mode_index(reduced)]
        subtotal = [0] * 3
        for b in range(n - d + 1):
            weights = tuple(u[n - d - b] * v[d] * w[b] for u, v, w, _ in table)
            full_mean, full_mode = ask(weights), oracle[mode_index(weights)]
            times = outer * comb(n - d, b)
            for i, lhood in enumerate(weights):
                contribution = times * lhood
                subtotal[i] += contribution
                if full_mean:
                    chosen["pairMean"][i] += contribution
                if full_mode:
                    chosen["pairMode"][i] += contribution
        for i, t in enumerate(subtotal):
            assert t == outer * reduced[i]
            mass[i] += t
            if red_mean:
                chosen["disagreeMean"][i] += t
            if red_mode:
                chosen["disagreeMode"][i] += t
    assert mass == [den] * 3
    return {key: tuple(F(v, den) for v in values) for key, values in chosen.items()}


def outcome(i, rate, oracle):
    """A rate mixes two complete trees, not independent draws per observation."""
    t = JOINT[i]
    base = F(
        sum(
            num
            for uv in CELLS
            for e, row in enumerate(t)
            for num in row
            if (uv != 0) == ((uv ^ e) != 0)
        ),
        4 * DEN,
    )
    xor = F(
        sum(
            num
            for uv in CELLS
            for e, row in enumerate(t)
            for num in row
            if (uv in (1, 2)) == ((uv ^ e) in (1, 2))
        ),
        4 * DEN,
    )
    # The two trees differ only when uv=00 and the probe disagrees.
    gain = F(sum(t[e][z] for e in (1, 2, 3) for z in (1, 2)), 4 * DEN)
    loss = F(t[0][1] + t[0][2], 4 * DEN)
    advantage = gain - loss - COST / 4
    assert advantage == F(31 - 70 * WORLD[i], 20000)
    assert oracle == int(advantage > 0)
    return {
        "orAccuracy": base + rate * (gain - loss),
        "xorAccuracy": xor,
        "probeRate": rate / 4,
        "net": base + rate * advantage,
        "oracleGap": (oracle - rate) * advantage,
        "probeDisagreement": abs(oracle - rate) / 4,
        "answerDisagreement": abs(oracle - rate) * (gain + loss),
        "fixes": rate * gain,
        "harms": rate * loss,
    }


def comparison(rows):
    result = {
        "overDisagreeMean": rows["pairMean"]["net"] - rows["disagreeMean"]["net"],
        "overPairMode": rows["pairMean"]["net"] - rows["pairMode"]["net"],
        "overIndependent": rows["pairMean"]["net"] - rows["independent"]["net"],
    }
    return {**rows, "pairMeanDeltas": result}


def evaluate(n):
    rates = allocation(n)
    rows = [
        {key: outcome(i, r[i], rates["oracle"][i]) for key, r in rates.items()}
        for i in range(3)
    ]
    average = {
        key: {
            metric: sum(world[key][metric] for world in rows) / 3
            for metric in rows[0][key]
        }
        for key in rates
    }
    assert all(
        average["pairMean"]["net"] >= average[k]["net"] for k in rates if k != "oracle"
    )
    assert all(r["oracleGap"] >= 0 for world in rows for r in world.values())
    return {
        "byLambda": {
            str(F(j, 4)): comparison(row) for j, row in zip(WORLD, rows, strict=True)
        },
        "prior": comparison(average),
        "fullCountClasses": comb(n + 2, 2),
    }


def witness(counts):
    w = likelihood(counts)
    mode = mode_index(w)
    return {
        "counts": counts,
        "mean": str(mean_lambda(w)),
        "mode": str(F(WORLD[mode], 4)),
        "meanAsks": ask(w),
        "modeAsks": ask(tuple(int(k == mode) for k in range(3))),
    }


def report():
    check_vertices()
    by_size = {str(n): evaluate(n) for n in SIZES}
    one = [witness(c) for c in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    four = [witness(c) for c in ((4, 0, 0), (0, 0, 4))]
    return {
        "study": "FENDER",
        "cost": str(COST),
        "threshold": "31/280",
        "bySize": by_size,
        "witnesses": {"1": one, "4": four},
        "checks": {
            "thresholdMatchesEnumeration": True,
            "oneMeanAlwaysAsks": all(w["meanAsks"] for w in one),
            "oneModeAsksOnlyOnDisagreement": [w["modeAsks"] for w in one]
            == [False, True, False],
            "fourSeparates": [w["meanAsks"] for w in four] == [True, False],
            "strictPriorGain": {
                str(n): by_size[str(n)]["prior"]["pairMeanDeltas"]["overDisagreeMean"]
                > 0
                for n in SIZES
                if n >= 4
            },
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(report(), indent=2, sort_keys=True, default=float, allow_nan=False)
    )
