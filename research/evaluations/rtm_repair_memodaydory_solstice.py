"""SOLSTICE. A single calibration decision after a possible cause change."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_polestar as p
from rtm_repair_memodaydory_polestar import t

HAZARDS = tuple(Q(i, 16) for i in (0, 1, 2, 4, 6, 8, 12, 16))
USES = (1, 16, 64, 256, 1024)


def update(prior):
    """P(U) given each calibration result. No forecast outcomes are shared."""
    prior = Q(prior)
    if not 0 <= prior <= 1:
        raise ValueError("invalid cause probability")
    match = (49 * prior + 37 * (1 - prior)) / 50
    yes = Q(49, 50) * prior / match
    no = Q(1, 50) * prior / (1 - match)
    if match * yes + (1 - match) * no != prior:
        raise ArithmeticError("inconsistent posterior")
    return match, yes, no


def expected_net(prior, rows, mass):
    """Mix hidden causes before optimizing a fresh F action for each observation."""
    left = prior.numerator
    right = prior.denominator - left
    net = weight = 0
    for up, down in rows:
        mix = tuple(
            (left * a + right * c, left * b + right * d)
            for (a, b), (c, d) in zip(up, down, strict=True)
        )
        weight += mix[0][0] + mix[1][0]
        net += p.play(mix, t.policy(mix))[-1]
    if weight != mass * prior.denominator:
        raise ArithmeticError("forecast mass")
    return Q(net, 128 * weight)


def threshold(gain):
    """The first positive integer reuse count strictly covering the audit fee."""
    return None if gain <= 0 else t.COST // gain + 1


def diagnosis(prior):
    return max(prior, 1 - prior)


def compare(previous, h, value):
    if previous not in ("U", "D"):
        raise ValueError("unknown cause")
    h = Q(h)
    prior = 1 - h if previous == "U" else h
    match, yes, no = update(prior)
    stable = yes < Q(1, 2) or no > Q(1, 2)

    def metric(fn):
        before = fn(prior)
        after = match * fn(yes) + (1 - match) * fn(no)
        gain = after - before
        if gain < 0:
            raise ArithmeticError("a calibration can be ignored")
        return {
            "before": before,
            "after": after,
            "gain": gain,
            "first": threshold(gain),
        }

    forecast = metric(value)
    cause = metric(diagnosis)
    if stable and cause["gain"]:
        raise ArithmeticError("unchanged strict leader")
    decisions = []
    for n in USES:
        f = n * forecast["gain"] > t.COST
        c = n * cause["gain"] > t.COST
        decisions.append(
            {
                "uses": n,
                "F": f,
                "diagnosis": c,
                "different": f != c,
                "F_net": forecast["before"] + max(0, forecast["gain"] - t.COST / n),
                "diagnosis_net": cause["before"] + max(0, cause["gain"] - t.COST / n),
            }
        )
    return {
        "previous": previous,
        "h": h,
        "prior_U": prior,
        "p_match": match,
        "U_if_match": yes,
        "U_if_mismatch": no,
        "same_strict_leader": stable,
        "improves_without_switch": stable and forecast["gain"] > 0,
        "F": forecast,
        "diagnosis": cause,
        "decisions": decisions,
    }


def study():
    bins, joint, _, scale = t.inputs()
    histories = t.data(bins, joint)
    rows = [p.branches(pair, reports) for pair in histories for reports in p.LIKELIHOOD]
    mass = len(bins) * scale ** (t.N + 2) * p.SCALE

    @cache
    def value(prior):
        return expected_net(prior, rows, mass)

    result = [compare(previous, h, value) for h in HAZARDS for previous in ("U", "D")]
    return {
        "study": "SOLSTICE",
        "histories": len(histories),
        "cost": t.COST,
        "rows": result,
        "units": "F includes mandatory reports and any per-item audit and natural probe. Before and after exclude the one calibration fee. Each decision compares uses times the gain to that fee. Nets deduct it per item when bought. Null first means no strict gain.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
