"""SPEARFISH. Why a source selector attains the best possible one-bit accuracy.

Condition on a source report z. For sensor j the conditional target mean given
A,B is c_j(p_j A + (1-p_j)B), with c_j=1-2f_j, p_1=7/8 or 1/8 according
to z, and p_2=delta*p_1+(1-delta)*(1-p_1). Both targets are centered. For
a binary code g in {-1,1}, the mass-weighted absolute means in its two cells
sum to |E[Y_j g]| because the signed masses sum to zero. Accuracy is one half
plus half this number. The decoder can depend on z and j and reverse signs.

Put a=E[A g], b=E[B g]. Both |a+b| and |a-b| are at most E|A +/- B|=1,
so |a|+|b|<=1. With u=p|c_1|, v=(1-p)|c_2|, the weighted absolute means
are bounded by W_A |a| + W_B |b| <= max(W_A,W_B), where W_A=u*p_1+v*p_2
and W_B=u+v-W_A. Either g=A or g=B attains the bound. The report interchanges
the two weights; their difference for z=0 is 3/4 times D=u+(2delta-1)v.
Follow the report if D>0, oppose it if D<0, and either if D=0.

Fixing a source before z gives accuracy 1/2+(u+v)/4. The same upper bound
holds for any fixed code, by averaging the preceding linear bound before
maximizing it. Report-dependent encoding adds 3|D|/16. Retaining both signs
uses E|p_j A+(1-p_j)B|=max(p_j,1-p_j), adding instead
3(u+|2delta-1|v)/16 to the fixed baseline. Thus full retention improves on
selection exactly if delta<1/2 and both weights are positive. This holds
throughout [0,1]^4 for independent uniform inputs, independent flips and
the stated independent report error. No second measurement is used.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

INPUTS = tuple(product((1, -1), repeat=2))
CODES = tuple(product((0, 1), repeat=4))
SELECT = tuple(tuple(int(x[j] < 0) for x in INPUTS) for j in (0, 1))
FULL = tuple(range(4))


def formula(p, delta, first_flip, second_flip):
    u = p * abs(1 - 2 * first_flip)
    v = (1 - p) * abs(1 - 2 * second_flip)
    d = u + (2 * delta - 1) * v
    fixed = Q(1, 2) + Q(1, 4) * (u + v)
    return {
        "fixed": fixed,
        "one": fixed + Q(3, 16) * abs(d),
        "full": fixed + Q(3, 16) * (u + abs(2 * delta - 1) * v),
        "direction": "follow" if d > 0 else "oppose" if d < 0 else "tie",
    }


def ledger(delta, f, g):
    """Unnormalized counts on a quarter grid, before mixing sensor questions.

    Each row is indexed by the observed report and later sensor. The encoder
    does not know the latter at the time it compresses the two input signs.
    """
    rows = {(z, j): [[0, 0] for _ in INPUTS] for z, j in product((0, 1), repeat=2)}
    for r, t, a, b, z in product((0, 1), repeat=5):
        weight = (
            (delta if t == r else 4 - delta)
            * (f if a else 4 - f)
            * (g if b else 4 - g)
            * (7 if r == z else 1)
        )
        for i, x in enumerate(INPUTS):
            rows[z, 0][i][int(x[r] * (-1) ** a > 0)] += weight
            rows[z, 1][i][int(x[t] * (-1) ** b > 0)] += weight
    if any(sum(sum(pair) for pair in row) != 4 * 8 * 4**3 for row in rows.values()):
        raise ArithmeticError("conditional mass")
    return rows


def decode(row, code):
    cells = defaultdict(lambda: [0, 0])
    for (neg, pos), bit in zip(row, code, strict=True):
        cells[bit][0] += neg
        cells[bit][1] += pos
    answers = {bit: 1 if pos >= neg else -1 for bit, (neg, pos) in cells.items()}
    return sum(cells[bit][int(answer > 0)] for bit, answer in answers.items()), answers


def hits_by_code(rows):
    return {
        code: tuple(tuple(decode(rows[z, j], code)[0] for j in (0, 1)) for z in (0, 1))
        for code in (*CODES, FULL)
    }


def compare(hits, p, delta, f, g):
    def score(code, z):
        left, right = hits[code][z]
        return p * left + (4 - p) * right

    den = 2 * 4 * 4 * 8 * 4**3
    sources = [tuple(score(code, z) for code in SELECT) for z in (0, 1)]
    fixed = Q(max(map(sum, zip(*sources, strict=True))), den)
    one = Q(sum(map(max, sources)), den)
    any_code = Q(sum(max(score(c, z) for c in CODES) for z in (0, 1)), den)
    fixed_code = Q(max(sum(score(c, z) for z in (0, 1)) for c in CODES), den)
    full = Q(sum(score(FULL, z) for z in (0, 1)), den)
    params = tuple(Q(v, 4) for v in (p, delta, f, g))
    exact = formula(*params)
    if sources[0] != sources[1][::-1]:
        raise ArithmeticError("report symmetry")
    if (fixed, one, full) != (exact["fixed"], exact["one"], exact["full"]):
        raise ArithmeticError("analytic score")
    if any_code != one or fixed_code != fixed or not fixed <= one <= full:
        raise ArithmeticError("source selection bound")
    if any(score(SELECT[z], z) != max(sources[z]) for z in (0, 1)) != (
        exact["direction"] == "oppose"
    ):
        raise ArithmeticError("selection direction")
    return {
        "parameters": params,
        "fixed_source": fixed,
        "fixed_code": fixed_code,
        "adaptive_source": one,
        "adaptive_code": any_code,
        "full": full,
        "gain_over_fixed": one - fixed,
        "gap_to_full": full - one,
        "direction": exact["direction"],
    }


def largest(rows, key):
    high = max(row[key] for row in rows)
    maximizers = [row["parameters"] for row in rows if row[key] == high]
    return {"value": high, "count": len(maximizers), "example": maximizers[0]}


def study():
    rows = []
    for delta, f, g in product(range(5), repeat=3):
        scores = hits_by_code(ledger(delta, f, g))
        rows.extend(compare(scores, p, delta, f, g) for p in range(5))
    return {
        "order": [
            "first_query_probability",
            "same_source_probability",
            "first_flip",
            "second_flip",
        ],
        "cases": len(rows),
        "rows": rows,
        "selection_equals_best_code": sum(
            row["adaptive_source"] == row["adaptive_code"] for row in rows
        ),
        "selection_beats_fixed": sum(row["gain_over_fixed"] > 0 for row in rows),
        "full_beats_selection": sum(row["gap_to_full"] > 0 for row in rows),
        "direction_counts": {
            key: sum(row["direction"] == key for row in rows)
            for key in ("follow", "oppose", "tie")
        },
        "max_gain_over_fixed": largest(rows, "gain_over_fixed"),
        "max_gap_to_full": largest(rows, "gap_to_full"),
        "proof": __doc__,
        "scope": "Encoder sees the source report before the sensor question. Decoder sees report, question index and retained code. A fixed encoder cannot use the report; its decoder still can. Prediction ties are positive.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
