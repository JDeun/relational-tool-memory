"""BRISTLEBIRD. Exact training with noisy duplicate flags.

Fresh test tools have two ordinary reports, no copy flag, and an optional
source inspection. All comparisons to perfect-flag assumptions share the
real noisy training observation and the same potential test response.
"""

import json
from fractions import Fraction as F
from functools import cache
from math import comb

import rtm_repair_memodaydory_wrybill as w

ERRORS = (F(), F(1, 16), F(1, 8), F(1, 4), F(3, 8), F(1, 2))
SIZES = (1, 4, 16)
ENVS = ("H", "L")
NAMES = ("known", "assumePerfect")


def noisy(groups, error):
    """Return equal/unflagged, equal/flagged, and unequal with either flag.

    Unequal reports cannot be copies. For a calibrated observer either
    flag then has the same likelihood ratio. Under the perfect assumption,
    an impossible copy flag on unequal reports is discarded on that tool
    only. The unflagged unequal pair has the same ratio as the pair alone.
    """
    equal, different, copy = groups
    if sum(groups) != 1 or not 0 <= error <= 1:
        raise ValueError("Invalid report law")
    return (
        equal * (1 - error) + copy * error,
        equal * error + copy * (1 - error),
        different,
    )


def likelihood(prob, counts):
    a, b, c = counts
    return prob[0] ** a * prob[1] ** b * prob[2] ** c


def histories(tools, groups, error):
    """Exact trinomial integration. The wrong belief never weights the data."""
    actual = [noisy(p, error) for p in groups]
    perfect = [noisy(p, F()) for p in groups]
    for a in range(tools + 1):
        for b in range(tools - a + 1):
            counts = (a, b, tools - a - b)
            mult = comb(tools, a) * comb(tools - a, b)
            mass = tuple(mult * likelihood(p, counts) for p in actual)
            if not sum(mass):
                continue
            assumed = tuple(likelihood(p, counts) for p in perfect)
            if not sum(assumed):
                raise ArithmeticError("Impossible training evidence")
            yield counts, mass, (mass[0] / sum(mass), assumed[0] / sum(assumed))


@cache
def test_plan(h):
    """Posterior mixture, never the estimated MAP class or the true class."""
    return tuple(
        w.decision(q, w.posterior(pair, h))
        for pair in w.observation("H", "ordinary")
        for q in w.PRIORS
    )


@cache
def paired(env, left, right):
    scores = dict.fromkeys(w.METRICS, F())
    actions = iter(zip(left, right, strict=True))
    for pair in w.observation("H", "ordinary"):
        mass, t = w.observation(env, "ordinary")[pair]
        for q in w.PRIORS:
            a, b = next(actions)
            for key, x in zip(w.METRICS, w.paired(q, t, a, b), strict=True):
                scores[key] += mass * x / len(w.PRIORS)
    return scores


def weighted(dest, values, mass):
    for k, v in values.items():
        dest[k] += mass * v


def metrics():
    return {e: dict.fromkeys(w.METRICS, F()) for e in ENVS}


def paired_loss(scores, results, map_fixed, map_lost):
    """Positive deltas favor known error over the perfect-flag assumption."""
    out = {}
    for env, values in {**scores, "mean": w.mean(scores)}.items():
        left, right = (results[k]["future"][env] for k in NAMES)
        hit = values["fixed"] - values["lost"]
        delta_cost = w.COST * (left["buy"] - right["buy"])
        net = hit - delta_cost
        if net != left["net"] - right["net"] or hit != left["hit"] - right["hit"]:
            raise ArithmeticError("Mismatched potential test observations")
        map_gain = map_fixed[env] - map_lost[env]
        a, b = (results[k]["environmentMAP"][env] for k in NAMES)
        if map_gain != a - b:
            raise ArithmeticError("Mismatched training observations")
        out[env] = {
            **{k: values[k] for k in ("fixed", "lost", "answerDiff", "inspectionDiff")},
            "hit": hit,
            "inspectionCostDelta": delta_cost,
            "net": net,
            "map": map_gain,
            "mapFixed": map_fixed[env],
            "mapLost": map_lost[env],
        }
    return out


def averages(row):
    row["mean"] = (row["H"] + row["L"]) / 2
    return row


def evaluate(tools, error):
    groups = tuple(w.groups(e, "audit") for e in ENVS)
    base = test_plan(w.HALF)
    maps = {k: dict.fromkeys(ENVS, F()) for k in NAMES}
    fixed, lost = (dict.fromkeys(ENVS, F()) for _ in range(2))
    totals = dict.fromkeys(ENVS, F())
    scores = {k: metrics() for k in NAMES}
    matched = metrics()
    for _, masses, beliefs in histories(tools, groups, error):
        plans = tuple(test_plan(h) for h in beliefs)
        for env, mass in zip(ENVS, masses, strict=True):
            if not mass:
                continue
            totals[env] += mass
            correct = [(h >= w.HALF) == (env == "H") for h in beliefs]
            fixed[env] += mass * (correct[0] and not correct[1])
            lost[env] += mass * (not correct[0] and correct[1])
            for k, hit, plan in zip(NAMES, correct, plans, strict=True):
                maps[k][env] += mass * hit
                weighted(scores[k][env], paired(env, plan, base), mass)
            weighted(matched[env], paired(env, *plans), mass)
    if any(x != 1 for x in totals.values()):
        raise ArithmeticError("Incomplete training law")
    fee = tools * w.COST
    results = {
        name: {
            "method": name,
            "tools": tools,
            "fee": fee,
            "feePerTool": w.COST,
            "environmentMAP": averages(maps[name]),
            "future": w.decorate(scores[name], fee),
        }
        for name in NAMES
    }
    results["ignore"] = control(tools, "ordinary")
    results["force"] = control(tools, "force")
    differences = paired_loss(matched, results, averages(fixed), averages(lost))
    if (
        differences["mean"]["net"] < 0
        or differences["mean"]["map"] < 0
        or results["known"]["future"]["mean"]["gain"] < 0
    ):
        raise ArithmeticError("Bayes optimality violated")
    if error == 0 and (
        differences["mean"]["answerDiff"] or differences["mean"]["inspectionDiff"]
    ):
        raise ArithmeticError("A perfect signal should agree")
    if error == w.HALF and results["known"]["future"]["mean"]["answerDiff"]:
        raise ArithmeticError("A fair noise signal carries no information")
    return {
        "tools": tools,
        "error": error,
        "arms": results,
        "lossAssumePerfect": differences,
        "conflictProbability": {
            env: 1 - (1 - error * p[1]) ** tools
            for env, p in zip(ENVS, groups, strict=True)
        },
    }


@cache
def control(tools, method):
    return w.evaluate(method, tools)


def compact(row):
    comparison = {}
    for key, arm in row["arms"].items():
        result = arm["future"]["mean"]
        comparison[key] = {
            "map": arm["environmentMAP"]["mean"],
            "trainingFee": arm["fee"],
            **{k: result[k] for k in ("hit", "buy", "net", "gain", "payback")},
        }
    return {
        "tools": row["tools"],
        "error": row["error"],
        "mean": comparison,
        "lossAssumePerfect": row["lossAssumePerfect"]["mean"]["net"],
    }


def study():
    rows = [evaluate(n, error) for n in SIZES for error in ERRORS]
    summary = {
        "comparison": [compact(r) for r in rows],
        "maxLossAssumePerfect": max(
            r["lossAssumePerfect"]["mean"]["net"] for r in rows
        ),
        "worseThanIgnore": {
            k: sum(r["arms"][k]["future"]["mean"]["gain"] < 0 for r in rows)
            for k in NAMES
        },
        "forceBeatsKnown": sum(
            r["arms"]["force"]["future"]["mean"]["net"]
            > r["arms"]["known"]["future"]["mean"]["net"]
            for r in rows
        ),
    }
    return {
        "summary": summary,
        "rows": rows,
        "testInspectionFee": w.COST,
        "trainingFeePerTool": {
            "ignore": F(),
            "known": w.COST,
            "assumePerfect": w.COST,
            "force": 2 * w.COST,
        },
        "note": (
            "Environment MAP favors H at ties. Test actions use the posterior mixture. Ignore declines the paid flag. "
            "Future gain, fixed and lost compare to free ordinary reports with no flag. "
            "lossAssumePerfect is known minus assumePerfect on paired training histories, test sources and potential replies. "
            "net includes the test inspection fee only. For Q fresh questions the net gain over ignore is Q*gain minus fee. "
            "Payback is the least nonnegative Q covering the fee, null if impossible. A contradictory flag is discarded locally with no refund. "
            "Force changes training events and is evaluated separately. Conflict probability refers to at least one flagged unequal pair."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
