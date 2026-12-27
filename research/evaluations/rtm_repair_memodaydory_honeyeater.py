"""HONEYEATER. Learn a common copy-flag error rate jointly with the environment.

Only the four counts of (agreement, flag) matter. Conditional on each category
the sign of the first report is uniform for every hypothesis. The training
likelihood sums over error rates *after* multiplying across all tools.
"""

import json
from collections import Counter
from fractions import Fraction as F
from functools import cache
from math import comb

import rtm_repair_memodaydory_wrybill as w

RATES = tuple(F(i, 16) for i in (0, 1, 2, 4, 6, 8))
SIZES = (1, 4, 16, 32)
ENVS = ("H", "L")
METHODS = ("joint", "coarse", "quarter", "known", "ignore")
BASE = 480 * 16


def emission(env, error):
    """Probabilities for equal clear, equal flagged, unequal clear, conflict."""
    match, diff, copy = w.groups(env, "audit")
    return (
        match * (1 - error) + copy * error,
        match * error + copy * (1 - error),
        diff * (1 - error),
        diff * error,
    )


def masses(env, error):
    nums = tuple(p * BASE for p in emission(env, error))
    if sum(nums) != BASE or any(p.denominator != 1 for p in nums):
        raise ArithmeticError("Inexact likelihood scaling")
    return tuple(map(int, nums))


def identify(rates):
    classes = {}
    for env in ENVS:
        for e in rates:
            classes.setdefault(masses(env, e), []).append((env, e))
    return {
        "hypotheses": 2 * len(rates),
        "distinct": len(classes),
        "allDistinct": len(classes) == 2 * len(rates),
        "collisions": [hyp for hyp in classes.values() if len(hyp) > 1],
    }


def policy(a, b):
    """Integer weights for H,L. Return the MAP and largest paid prior offset.

    On equal reports, |E[t]|=(18a+2b)/(25(a+b)). Inspection beats skipping
    exactly if 32|E[t]| > 4|j-8|+1 for prior j/16. A difference never pays.
    """
    if a + b <= 0:
        raise ValueError("Impossible observation")
    bound = (32 * (18 * a + 2 * b) - 25 * (a + b) - 1) // (100 * (a + b))
    return (int(a < b), bound)


def action(pair, j, limit):
    if pair[0] != pair[1] or abs(j - 8) > limit:
        return False, (int(j > 8),) * 2
    return True, (0, 1) if pair[0] > 0 else (1, 0)


@cache
def followup(env, limit):
    scores = dict.fromkeys(w.METRICS, F())
    for pair, (mass, t) in w.observation(env, "ordinary").items():
        for j, q in enumerate(w.PRIORS, 1):
            use = action(pair, j, limit)
            skip_training = w.decision(q, w.posterior(pair, w.HALF))
            metrics = w.paired(q, t, use, skip_training)
            for k, val in zip(w.METRICS, metrics, strict=True):
                scores[k] += mass * val / len(w.PRIORS)
    return scores


def integrate(n, rates):
    """Counter keys are (true environment, MAP environment, inspection pattern).

    We pool the true H,L conditions with equal mass separately for each rate.
    Coarse pools both disagreement cells before computing its likelihood.
    """
    # Adjacent hypotheses have the same error rate and opposing environments.
    laws = [masses(e, r) for r in rates for e in ENVS]
    powers = [[[x**i for i in range(n + 1)] for x in (*p, p[2] + p[3])] for p in laws]
    offset = 2 * rates.index(F(1, 4))
    result = [{k: Counter() for k in METHODS} for _ in rates]
    for clear in range(n + 1):
        for flagged in range(n - clear + 1):
            remaining = n - clear - flagged
            factor = comb(n, clear) * comb(n - clear, flagged)
            common = [p[0][clear] * p[1][flagged] for p in powers]
            compressed = [
                v * p[4][remaining] for v, p in zip(common, powers, strict=True)
            ]
            coarse = policy(sum(compressed[::2]), sum(compressed[1::2]))
            for conflicts in range(remaining + 1):
                count = factor * comb(remaining, conflicts)
                weights = [
                    v * p[2][remaining - conflicts] * p[3][conflicts]
                    for v, p in zip(common, powers, strict=True)
                ]
                general = policy(sum(weights[::2]), sum(weights[1::2]))
                quarter = policy(weights[offset], weights[offset + 1])
                for i, counts in enumerate(result):
                    a, b = weights[2 * i], weights[2 * i + 1]
                    if not (a or b):
                        continue
                    choices = (general, coarse, quarter, policy(a, b), policy(1, 1))
                    for env, weight in enumerate((a, b)):
                        if weight:
                            total = count * weight
                            for name, choice in zip(METHODS, choices, strict=True):
                                counts[name][(env, *choice)] += total
    return result


def metrics(hist, denominator, fee):
    if sum(hist.values()) != denominator:
        raise ArithmeticError("Training probabilities do not sum to one")
    scores = dict.fromkeys(w.METRICS, F())
    hits = 0
    for (env, guess, limit), mass in hist.items():
        hits += mass * (env == guess)
        for k, v in followup(ENVS[env], limit).items():
            scores[k] += mass * v
    scores = {k: x / denominator for k, x in scores.items()}
    base = w.mean({e: w.followup(e, w.HALF) for e in ENVS})
    gain = scores["net"] - base["net"]
    if gain != scores["fixed"] - scores["lost"] - w.COST * (
        scores["buy"] - base["buy"]
    ):
        raise ArithmeticError("Unmatched utility")
    return {
        **scores,
        "map": F(hits, denominator),
        "trainingFee": fee,
        "gain": gain,
        "payback": w.recover(fee, gain),
    }


def evaluate(n, rates=RATES):
    hist = integrate(n, rates)
    denominator = 2 * BASE**n

    def summarize(counts, den):
        return {
            name: metrics(counts[name], den, 0 if name == "ignore" else n * w.COST)
            for name in METHODS
        }

    specific = [
        {"error": rate, "arms": summarize(counts, denominator)}
        for rate, counts in zip(rates, hist, strict=True)
    ]
    aggregate = {k: sum((c[k] for c in hist), Counter()) for k in METHODS}
    avg = summarize(aggregate, denominator * len(rates))
    for metric in ("map", "net"):
        if avg["joint"][metric] < max(
            avg[k][metric] for k in ("coarse", "quarter", "ignore")
        ):
            raise ArithmeticError("Posterior mixture is dominated under its own prior")
        for row in specific:
            arms = row["arms"]
            if any(arms["known"][metric] < v[metric] for v in arms.values()):
                raise ArithmeticError("Known error oracle exceeded")
    return {"tools": n, "histograms": comb(n + 3, 3), "byError": specific, "mean": avg}


def study():
    for env, t in zip(ENVS, (F(18, 25), F(2, 25)), strict=True):
        observed = w.observation(env, "ordinary")
        if observed[1, 1, None][1] != t or observed[1, -1, None][1] != 0:
            raise ArithmeticError("Incorrect test thresholds")
    rows = [evaluate(n) for n in SIZES]
    summary = {
        "identifiability": identify(RATES),
        "comparison": [
            {
                "tools": r["tools"],
                "arms": {
                    k: {
                        m: v[m] for m in ("map", "hit", "buy", "net", "gain", "payback")
                    }
                    for k, v in r["mean"].items()
                },
                "conflictNetGain": r["mean"]["joint"]["net"]
                - r["mean"]["coarse"]["net"],
                "knownNetAdvantage": r["mean"]["known"]["net"]
                - r["mean"]["joint"]["net"],
            }
            for r in rows
        ],
    }
    return {
        "rows": rows,
        "summary": summary,
        "flagCost": w.COST,
        "inspectionCost": w.COST,
        "note": (
            "Each rate averages H and L equally. The mean averages over rates before computing payback. "
            "MAP ties favor H. Predictions use posterior mixtures. Coarse retains mismatches but drops their flag, without a refund. "
            "Ignore never buys training flags. Fresh test tools receive only ordinary reports. "
            "fixed, lost, inspectionDiff, answerDiff and gain are paired against ignore. net includes test fees only. "
            "Payback is the first nonnegative Q with Q times gain covering trainingFee, null if impossible."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
    )
