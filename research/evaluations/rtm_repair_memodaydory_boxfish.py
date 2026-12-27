"""BOXFISH. Exact value of choosing a one-bit encoder after a source report."""

import json
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

BITS = (0, 1)
INPUTS = tuple(product(BITS, repeat=2))
ENCODERS = tuple(product(BITS, repeat=4))
A = tuple(a for a, _ in INPUTS)
B = tuple(b for _, b in INPUTS)
BOTH = tuple(range(4))
DELTAS = tuple(F(i, 4) for i in range(5))
FEES = (F(0), F(1, 32), F(1, 8))


def likelihood(report, source):
    return F(7 if report == source else 1, 8)


def cells(delta, first, encoder):
    """Unconditional joint masses keyed only by the information at decision time.

    The table in a cell has axes [potential paid report][target sign bit].
    The first report is fixed here, so the sum of all cell masses is 1/2.
    """
    if not 0 <= delta <= 1 or first not in BITS or len(encoder) != 4:
        raise ValueError("invalid distribution, report or encoder")
    tables = {}
    for r, t, sensor, index in product(BITS, BITS, BITS, range(4)):
        # Uniform r, queried sensor and input pair. The two signs are never
        # available to the decoder except through encoder[index].
        prior = (delta if r == t else 1 - delta) * F(1, 16)
        weight = prior * likelihood(first, r)
        source = (r, t)[sensor]
        truth = INPUTS[index][source]
        key = (sensor, encoder[index])
        if key not in tables:
            tables[key] = [[F(0), F(0)], [F(0), F(0)]]
        for second in BITS:
            tables[key][second][truth] += weight * likelihood(second, source)
    if sum(sum(map(sum, v)) for v in tables.values()) != F(1, 2):
        raise ArithmeticError("first report probability")
    return tables


class Decision(NamedTuple):
    ask: bool
    plain: int
    answers: tuple
    mass: F
    hits: F
    without: F


def answer(row):
    return int(row[1] >= row[0])


def choose(table, fee):
    """Do not consult a specific second report before deciding to buy it."""
    plain_mass = tuple(map(sum, zip(*table, strict=True)))
    mass = sum(plain_mass)
    plain = answer(plain_mass)
    without = plain_mass[plain]
    contingent = tuple(answer(row) for row in table)
    with_probe = sum(row[label] for row, label in zip(table, contingent, strict=True))
    ask = with_probe - without > fee * mass
    return Decision(
        ask,
        plain,
        contingent if ask else (plain, plain),
        mass,
        with_probe if ask else without,
        without,
    )


def check_cell(delta, first, sensor, encoder, code, decision, fee):
    """Independent posterior shortcut using signed sums inside each code."""
    # r is uniform, hence Pr(r=1 | first) equals Pr(first | r=1).
    p = likelihood(first, 1)
    if sensor == 1:
        p = delta * p + (1 - delta) * (1 - p)
    group = [ab for ab, v in zip(INPUTS, encoder, strict=True) if v == code]
    a, b = (sum(2 * bit - 1 for bit in axis) for axis in zip(*group, strict=True))
    signed = tuple(
        ((1 - p) * a * likelihood(y, 0) + p * b * likelihood(y, 1)) / 16 for y in BITS
    )
    mass = F(len(group), 16)
    untested = (mass + abs(sum(signed))) / 2
    tested = (mass + sum(map(abs, signed))) / 2
    ask = tested - untested > fee * mass
    plain = int(sum(signed) >= 0)
    replies = tuple(int(z >= 0) for z in signed) if ask else (plain, plain)
    if decision != Decision(
        ask, plain, replies, mass, tested if ask else untested, untested
    ):
        raise ArithmeticError("posterior contraction")


class Value(NamedTuple):
    hit: F
    checks: F
    net: F
    without: F

    def combine(self, other):
        return Value(*(a + b for a, b in zip(self, other, strict=True)))


def score(delta, first, encoder, tables, fee):
    """Contribution, including Pr(first), for a single encoder and report."""
    hit = checks = without = F(0)
    for (sensor, code), table in tables.items():
        d = choose(table, fee)
        check_cell(delta, first, sensor, encoder, code, d, fee)
        hit += d.hits
        if d.ask:
            checks += d.mass
        without += d.without
    return Value(hit, checks, hit - fee * checks, without)


def label(encoder):
    return "both" if encoder == BOTH else "".join(map(str, encoder))


def best(scores, pairs):
    """Each encoder is committed before seeing either the input pair or query."""
    values = {pair: scores[0, pair[0]].combine(scores[1, pair[1]]) for pair in pairs}
    top = max(v.net for v in values.values())
    ties = [pair for pair, v in values.items() if v.net == top]
    chosen = min(ties, key=lambda pair: (values[pair].checks, pair))
    v = values[chosen]
    return v, {
        "encoder_by_report": list(map(label, chosen)),
        "hit": str(v.hit),
        "extra_checks": str(v.checks),
        "net": str(v.net),
        "same_encoder_without_checks": str(v.without),
        "net_gain_from_checks": str(v.net - v.without),
        "net_optima": len(ties),
        "max_checks_among_optima": str(max(values[k].checks for k in ties)),
        "candidate_pairs": len(values),
    }


def compare(delta, fee, scores):
    choices = {
        "adaptive": product(ENCODERS, repeat=2),
        "fixed": ((e, e) for e in ENCODERS),
        "select": product((A, B), repeat=2),
        "full": ((BOTH, BOTH),),
    }
    values, policies = {}, {}
    for name, pairs in choices.items():
        v, details = best(scores, pairs)
        if not 0 <= v.checks <= 1 or not F(1, 2) <= v.without <= v.net <= v.hit <= 1:
            raise ArithmeticError("utility outside feasible bounds")
        if v.net != v.hit - fee * v.checks:
            raise ArithmeticError("incorrect verification fee")
        values[name], policies[name] = v, details
    adaptive = values["adaptive"]
    fixed = values["fixed"]
    select = values["select"]
    full = values["full"]
    if not max(fixed.net, select.net) <= adaptive.net <= full.net:
        raise ArithmeticError("policy nesting")
    for name, v in values.items():
        policies[name]["net_gain_vs_fixed"] = str(v.net - fixed.net)
    return {
        "delta": str(delta),
        "fee": str(fee),
        "policies": policies,
        "adaptive_minus_fixed": {
            "net": str(adaptive.net - fixed.net),
            "hits": str(adaptive.hit - fixed.hit),
            "extra_checks": str(adaptive.checks - fixed.checks),
        },
        "full_minus_adaptive": str(full.net - adaptive.net),
        "adaptive_minus_select": str(adaptive.net - select.net),
        "adaptive_improves": adaptive.net > fixed.net,
        "selection_optimal": adaptive.net == select.net,
    }


def study():
    rows = []
    for delta in DELTAS:
        grouped = {
            (first, e): cells(delta, first, e)
            for first in BITS
            for e in (*ENCODERS, BOTH)
        }
        for fee in FEES:
            scores = {
                (first, e): score(delta, first, e, tables, fee)
                for (first, e), tables in grouped.items()
            }
            rows.append(compare(delta, fee, scores))
    return {
        "rows": rows,
        "conditions": len(rows),
        "adaptive_improvements": sum(v["adaptive_improves"] for v in rows),
        "selection_optima": sum(v["selection_optimal"] for v in rows),
        "encoder_key": {
            "order": ["--", "-+", "+-", "++"],
            "A": label(A),
            "B": label(B),
        },
        "online_input_bits": {"adaptive": 1, "fixed": 1, "select": 1, "full": 2},
        "separate_first_report_bits": 1,
        "audit_input_bits": 2,
        "note": "Encoder strings list the transmitted bit for each input in order. Each pair of strings specifies first report 0 then 1. All decoders keep that report. Fixed uses one function regardless of report. Select chooses A or B by report. Full keeps both inputs. Quantities are exact unconditional expectations. Extra checks exclude the common first probe. Answer ties give positive and probe ties stop. Encoder ties prefer fewer expected checks then lexicographic truth tables. The audit log is unavailable to the decoder.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, separators=(",", ":")))
