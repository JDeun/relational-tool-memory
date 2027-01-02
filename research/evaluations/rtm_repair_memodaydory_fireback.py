"""FIREBACK. Can a second signal profitably resolve two proposed answers?"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_figbird as f
import rtm_repair_memodaydory_spinebill as s

ERRORS = (Q(1, 8), Q(1, 4), Q(3, 8))
MULTIPLIERS = (1, 2, 4, 8, 16)


@cache
def posterior(prior, u, v, error, reply):
    """A source audit is optional. Zero reply means no audit."""
    z = reply * (1 - 2 * error)
    prob = (1 + prior * z) / 2 if reply else Q(1)
    source_mean = (prior + z) / (1 + prior * z)
    m = ((1 - source_mean) * u + (1 + source_mean) * v) / 2
    return prob, m


@cache
def reference(truth, u, v, error, multiplier):
    """Commit before seeing the source audit or considering a second signal."""
    _, base = posterior(truth, u, v, error, 0)
    checked = [posterior(truth, u, v, error, z) for z in s.SIGNS]
    value = sum(p * abs(m) for p, m in checked) - abs(base)
    assert sum(p * m for p, m in checked) == base
    return s.SIGNS if value > 2 * multiplier * s.COST else (0,)


def cells(truth, estimate, u, v, error, multiplier):
    for reply in reference(truth, u, v, error, multiplier):
        prob, m = posterior(truth, u, v, error, reply)
        _, other = posterior(estimate, u, v, error, reply)
        best = f.hit(m, s.sign(m))
        alt = f.hit(m, s.sign(other))
        different = s.sign(m) != s.sign(other)
        assert best - alt == abs(m) * different
        # Only disagreement permits a change. The extra signal measures
        # the target itself with independent error, not the source.
        after, buy, swap, _ = f.additional(m, different, Q(1, 4))
        oracle = Q(1) if different else best
        assert best + buy * s.COST <= after <= oracle
        assert buy == (different and abs(m) < Q(15, 32))
        yield (
            prob,
            {
                "primary_buy": int(reply != 0),
                "reference": best,
                "symmetric": alt,
                "gap": best - alt,
                "disagree": int(different),
                "checked_disagree": int(different and reply != 0),
                "stop_disagree": int(different and reply == 0),
                "tie_disagree": int(different and m == 0),
                "abs_on_disagree": abs(m) * different,
                "oracle": oracle,
                "extra_buy": buy,
                "extra_switch": swap,
                "extra_success": after,
            },
        )


def finish(t, multiplier):
    mass = t["disagree"]
    assert mass == t["checked_disagree"] + t["stop_disagree"]
    assert t["gap"] == t["abs_on_disagree"] == t["reference"] - t["symmetric"]
    assert t["oracle"] - t["reference"] == (mass - t["gap"]) / 2
    primary = multiplier * s.COST * t["primary_buy"]
    extra = s.COST * t["extra_buy"]
    gain = t["extra_success"] - extra - t["reference"]
    assert gain >= 0 and (gain > 0) == (t["extra_buy"] > 0)
    return {
        **t,
        "conditional_gap": t["gap"] / mass if mass else None,
        "conditional_mean_abs": t["abs_on_disagree"] / mass if mass else None,
        "primary_cost": primary,
        "reference_net": t["reference"] - primary,
        "oracle_gain": t["oracle"] - t["reference"],
        "extra_cost": extra,
        "extra_net": t["extra_success"] - primary - extra,
        "extra_gain": gain,
        "positive_value": gain > 0,
    }


def evaluate(law, error, multiplier):
    t = defaultdict(Q)
    total = Q(0)
    uniform = Q(1, 32 * len(s.MEANS) ** 2)
    for h in product(s.SIGNS, repeat=5):
        estimate = Q(sum(h), 8)
        truth = estimate if law == "symmetric" else s.source(h, Q(1, 4), law)
        for u, v in product(s.MEANS, repeat=2):
            for prob, row in cells(truth, estimate, u, v, error, multiplier):
                mass = uniform * prob
                total += mass
                for name, value in row.items():
                    t[name] += mass * value
    assert total == 1
    return {
        "law": law,
        "error": error,
        "multiplier": multiplier,
        **finish(t, multiplier),
    }


def study():
    rows = [evaluate(*args) for args in product(f.LAWS, ERRORS, MULTIPLIERS)]
    return {"rows": rows, "positive_count": sum(x["positive_value"] for x in rows)}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
