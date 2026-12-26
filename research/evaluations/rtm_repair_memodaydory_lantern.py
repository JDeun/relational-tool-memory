"""LANTERN. Compare auditing report conflicts with auditing predictive value."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm, prod
from typing import NamedTuple

import rtm_repair_memodaydory_davis as d
import rtm_repair_memodaydory_deneb as den

N = 8
RATES = tuple(Q(x, 16) for x in (0, 1, 2, 4, 8))
GROUPS = ("agree", "disagree")
AUDITS = ("never", "always", "conflict", "select")
METHODS = ("skip", *AUDITS, "optional", "optional_no_audit")


class Score(NamedTuple):
    # Hit masses are scaled by 128. Each observation costs one mass unit.
    H: int
    J: int
    checks: int
    reports: int = 0
    audits: int = 0

    @property
    def net(self):
        return (self.H + self.J) // 2 - self.checks - self.reports - self.audits

    def rates(self, mass):
        return {
            "H": Q(self.H, 128 * mass),
            "J": Q(self.J, 128 * mass),
            "checks": Q(self.checks, mass),
            "reports": Q(self.reports, mass),
            "audits": Q(self.audits, mass),
            "net": Q(self.net, 128 * mass),
        }


def channel(c):
    """Likelihoods times 64. Either order of conflicting reports is uninformative."""
    if c not in RATES:
        raise ValueError("unregistered common flip rate")
    shift = int(48 * c)
    return ((49 - shift, 1 + shift), (1 + shift, 49 - shift), (14, 14))


def histories():
    worlds = list(product(d.NOISE, d.EDGE, (-1, 0, 1)))
    natural = [d.histogram(d.ep.law(*w)) for w in worlds]
    plus = []
    for noise, _, sigma in worlds:
        center = den.forced(noise, sigma, Q(1, 2))
        # Half the mixed records have a correct first reading by exchangeability.
        p = center[0] + center[3] + (center[1] + center[4]) / 2
        if p != (1 + sigma * (1 - 2 * noise)) / 2:
            raise ArithmeticError("controlled sign law")
        plus.append(p)
    scale = lcm(
        *(x.denominator for row in natural for x in row), *(x.denominator for x in plus)
    )
    bins = [tuple(int(x * scale) for x in row) for row in natural]
    block = []
    for row, p in zip(bins, plus, strict=True):
        m = d.mix(row, d.ROWS)
        u = int(scale * p)
        block.append(tuple(r * v for r in (u, scale - u) for v in m))
    rows = []
    for sample, _, mult in d.histories(N):
        weights = [mult * prod(row[i] for i in sample) for row in bins]
        pair = d.mix(weights, block)
        if pair[0] + pair[5] != sum(weights) * scale**2:
            raise ArithmeticError("wrong history mass")
        rows.append((pair[:5], pair[5:]))
    mass = len(worlds) * scale ** (N + 2)
    if len(rows) != comb(N + 5, 5) or sum(a[0] + b[0] for a, b in rows) != mass:
        raise ArithmeticError("incomplete history mixture")
    return rows, mass


def best_action(kind):
    # Precompute linear net values. First maximum uses the DAVIS tie order.
    names = d.labels(kind)
    basis = [tuple(int(i == j) for i in range(5)) for j in range(5)]
    forms = [tuple(d.scores(kind, name, row)[-1] for row in basis) for name in names]

    def best(row):
        n, a, g, b, c = row
        values = [u * n + v * a + w * g + x * b + y * c for u, v, w, x, y in forms]
        high = max(values)
        h, j, checks, net = d.scores(kind, names[values.index(high)], row)
        if net != high or checks % 128:
            raise ArithmeticError("linear payoff mismatch")
        return Score(h, j, checks // 128)

    return best


def combine(scores):
    return Score(*map(sum, zip(*scores, strict=True)))


def evaluate(rows, mass, kind, c):
    likelihoods = channel(c)
    best = best_action(kind)
    totals = {key: Score(0, 0, 0) for key in METHODS}
    # Within each report type track weight, gain if all audited, gain if
    # selected, and the weights of strictly beneficial and tied audits.
    stats = {k: [0] * 5 for k in GROUPS}
    for pair in rows:
        # Auditing reveals the true sign, so the natural action after an
        # audit depends only on that sign and the observed history.
        informed = tuple(map(best, pair))
        prior = best(d.mix((64, 64), pair))
        branches = {key: [] for key in AUDITS}
        for i, kernel in enumerate(likelihoods):
            m = d.mix(kernel, pair)
            n = m[0]
            plain = best(m)._replace(reports=n)
            checked = Score(*d.mix(kernel, informed))._replace(reports=n, audits=n)
            gain = checked.net - plain.net
            if gain < -n:
                raise ArithmeticError("free information lost value")
            conflict = i == 2
            group = stats[GROUPS[conflict]]
            group[0] += n
            group[1] += gain
            group[2] += max(gain, 0)
            group[3] += n if gain > 0 else 0
            group[4] += n if gain == 0 else 0
            branches["never"].append(plain)
            branches["always"].append(checked)
            branches["conflict"].append(checked if conflict else plain)
            branches["select"].append(checked if gain > 0 else plain)
        selected = {method: combine(items) for method, items in branches.items()}
        selected["skip"] = prior
        for key, method in (("optional", "select"), ("optional_no_audit", "never")):
            # Pay for a report pair only on the basis of the history,
            # before seeing the report or the underlying sign.
            use = selected[method]
            selected[key] = use if use.net > prior.net else prior
        for key, item in selected.items():
            totals[key] = combine((totals[key], item))
    denominator = 64 * mass
    policies = {k: v.rates(denominator) for k, v in totals.items()}
    groups = {}
    for key, (weight, gain, positive, chosen, ties) in stats.items():
        if weight != (50 if key == "agree" else 14) * mass:
            raise ArithmeticError("report frequency mismatch")
        groups[key] = {
            "probability": Q(weight, denominator),
            "always_gain": Q(gain, 128 * weight),
            "gross_value": Q(gain + weight, 128 * weight),
            "select_gain": Q(positive, 128 * weight),
            "select_audits": Q(chosen, weight),
            "tie": Q(ties, weight),
        }
    if totals["select"].net < max(totals[k].net for k in AUDITS):
        raise ArithmeticError("suboptimal selection")
    if totals["optional"].net < max(v.net for v in totals.values()):
        raise ArithmeticError("suboptimal before reports")
    if totals["select"].net - totals["never"].net != sum(x[2] for x in stats.values()):
        raise ArithmeticError("conditional gains do not reconcile")
    if totals["conflict"].net - totals["never"].net != stats["disagree"][1]:
        raise ArithmeticError("conflict gain mismatch")
    return {
        "kind": kind,
        "c": c,
        "policies": policies,
        "groups": groups,
        "select_minus_conflict": policies["select"]["net"]
        - policies["conflict"]["net"],
    }


def study():
    data, mass = histories()
    rows = []
    for kind in den.KINDS:
        block = [evaluate(data, mass, kind, c) for c in RATES]
        for row in block:
            if row["groups"]["disagree"] != block[0]["groups"]["disagree"]:
                raise ArithmeticError("disagreement cannot identify the common flip")
            for key in ("skip", "always"):
                if row["policies"][key] != block[0]["policies"][key]:
                    raise ArithmeticError("unchanged information")
        random = block[-1]["policies"]
        if random["never"]["net"] != random["skip"]["net"] - Q(1, 128):
            raise ArithmeticError("common randomization")
        rows.extend(block)
    return {
        "study": "LANTERN",
        "histograms": len(data),
        "n": N,
        "cost": Q(1, 128),
        "units": "H is bit accuracy and J is simultaneous accuracy. Checks are on the natural tool. Reports count pairs. Audits reveal D. Group gains are conditional on the report type, relative to never auditing. Gross value omits the audit fee.",
        "methods": "Skip declines reports. Never, always, conflict and select require reports. Optional chooses whether to buy reports with selective audits allowed. Optional_no_audit makes the same purchase decision without the audit option.",
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
