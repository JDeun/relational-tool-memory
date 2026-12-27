"""WRYBILL. Separate repeated reports from independent evidence.

An environment persists across tools. Every new tool samples its own sign.
Only two unlabelled reports are available on the test tool regardless of how
the training tools were observed. All probabilities and paybacks are exact.
"""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import ceil, comb

HALF = F(1, 2)
COST = F(1, 64)
MAG = {"H": F(3, 4), "L": F(1, 4)}
COPY = {"H": F(0), "L": F(8, 15)}
FEES = {"ordinary": F(0), "audit": COST, "force": 2 * COST}
SIZES = (0, 1, 2, 4, 8, 16, 32)
PRIORS = tuple(F(i, 16) for i in range(1, 16))
METRICS = ("hit", "buy", "net", "fixed", "lost", "inspectionDiff", "answerDiff")


@cache
def reports(magnitude, copy_rate, reveal):
    """Return mass and conditional mean t by ordered observed outcome."""
    mass = {}
    first = {}
    for direction, x, y in product((-1, 1), repeat=3):
        t = direction * magnitude
        px = (1 + t * x) / 2
        for copied, likelihood in (
            (True, copy_rate * (x == y)),
            (False, (1 - copy_rate) * (1 + t * y) / 2),
        ):
            key = (x, y, copied if reveal else None)
            w = HALF * px * likelihood
            mass[key] = mass.get(key, F()) + w
            first[key] = first.get(key, F()) + w * t
    if sum(mass.values()) != 1 or sum(first.values()) != 0:
        raise ArithmeticError("Invalid signed report law")
    return {k: (v, first[k] / v) for k, v in mass.items() if v}


@cache
def observation(env, method):
    return reports(
        MAG[env], F(0) if method == "force" else COPY[env], method == "audit"
    )


def groups(env, method):
    agree = disagree = copied = F()
    for (x, y, c), (mass, _) in observation(env, method).items():
        if c:
            copied += mass
        elif x == y:
            agree += mass
        else:
            disagree += mass
    return agree, disagree, copied


def compressed(h, l, n):
    """Any confirmed copy identifies L. Otherwise the count of agreements
    is sufficient because the signs within each category are uniform.
    """
    if h[2]:
        raise ArithmeticError("H never copies")
    rows = []
    for a in range(n + 1):
        rows.append(tuple(comb(n, a) * p[0] ** a * p[1] ** (n - a) for p in (h, l)))
    if n and l[2]:
        rows.append((F(), 1 - (1 - l[2]) ** n))
    if any(sum(column) != 1 for column in zip(*rows, strict=True)):
        raise ArithmeticError("Incomplete training distribution")
    return rows


def likelihoods(method, n):
    return compressed(groups("H", method), groups("L", method), n)


@cache
def joint(q, t):
    """Latent source (row) and potential response (column), A before B."""
    hit = (1 + t) / 2
    return (((1 - q) * hit, (1 - q) * (1 - hit)), (q * (1 - hit), q * hit))


@cache
def decision(q, t):
    a, b = joint(q, t)
    gain = sum(max(i, j) for i, j in zip(a, b, strict=True)) - max(q, 1 - q)
    if gain <= COST:
        return False, (int(q > HALF),) * 2
    return True, tuple(int(j > i) for i, j in zip(a, b, strict=True))


@cache
def paired(q, true_t, action, baseline):
    """Score both policies on the same source and fresh potential response."""
    paid, answers = action
    buy, old = baseline
    hit = fixed = lost = F()
    for source, row in enumerate(joint(q, true_t)):
        for report, weight in enumerate(row):
            yes = answers[report] == source
            prior = old[report] == source
            hit += weight * yes
            fixed += weight * (yes and not prior)
            lost += weight * (prior and not yes)
    return (hit, F(paid), hit - COST * paid, fixed, lost, F(paid != buy), fixed + lost)


@cache
def posterior(key, h):
    """The test pair has equal mass in both environments. Check before mixing."""
    a, t = observation("H", "ordinary")[key]
    b, u = observation("L", "ordinary")[key]
    if a != b:
        raise ArithmeticError("Ordinary evidence distinguishes H from L")
    return h * t + (1 - h) * u


@cache
def followup(env, h):
    values = dict.fromkeys(METRICS, F())
    for key, (mass, true_t) in observation(env, "ordinary").items():
        believed = posterior(key, h)
        initial = posterior(key, HALF)
        for q in PRIORS:
            metrics = paired(q, true_t, decision(q, believed), decision(q, initial))
            for k, value in zip(METRICS, metrics, strict=True):
                values[k] += mass * value / len(PRIORS)
    return values


def mean(metrics):
    return {k: (metrics["H"][k] + metrics["L"][k]) / 2 for k in metrics["H"]}


def recover(fee, gain):
    """Smallest nonnegative number of fresh questions covering the fee."""
    if not fee:
        return 0
    return ceil(fee / gain) if gain > 0 else None


def decorate(scores, fee):
    full = {**scores, "mean": mean(scores)}
    baseline = {e: followup(e, HALF) for e in MAG}
    baseline["mean"] = mean(baseline)
    result = {}
    for env, values in full.items():
        ref = baseline[env]
        hit_gain = values["fixed"] - values["lost"]
        gain = values["net"] - ref["net"]
        if values["hit"] - ref["hit"] != hit_gain or gain != hit_gain - COST * (
            values["buy"] - ref["buy"]
        ):
            raise ArithmeticError("Paired effects disagree")
        result[env] = {
            **values,
            "hitGain": hit_gain,
            "inspectionCostDelta": COST * (values["buy"] - ref["buy"]),
            "gain": gain,
            "payback": recover(fee, gain),
        }
    return result


def evaluate(method, n):
    score = {env: dict.fromkeys(METRICS, F()) for env in MAG}
    correct = dict.fromkeys(MAG, F())
    for a, b in likelihoods(method, n):
        h = a / (a + b)
        chosen = "H" if a >= b else "L"
        for env, mass in zip(MAG, (a, b), strict=True):
            if env == chosen:
                correct[env] += mass
            if mass:
                for k, value in followup(env, h).items():
                    score[env][k] += mass * value
    correct["mean"] = sum(correct.values()) / 2
    fee = n * FEES[method]
    result = decorate(score, fee)
    if result["mean"]["gain"] < 0:
        raise ArithmeticError("Negative value of training information")
    return {
        "tools": n,
        "method": method,
        "fee": fee,
        "feePerTool": FEES[method],
        "environmentMAP": correct,
        "future": result,
    }


def study():
    distribution = {}
    for method in FEES:
        distribution[method] = {}
        for env in MAG:
            distribution[method][env] = [
                {"pair": (x, y), "copied": copy, "mass": p, "posteriorT": t}
                for (x, y, copy), (p, t) in observation(env, method).items()
            ]
    controls = {
        name: decorate({e: followup(e, h) for e, h in choice.items()}, F())
        for name, choice in (
            ("assumeH", {"H": F(1), "L": F(1)}),
            ("assumeL", {"H": F(0), "L": F(0)}),
            ("noTraining", dict.fromkeys(MAG, HALF)),
            ("oracle", {"H": F(1), "L": F(0)}),
        )
    }
    rows = [evaluate(method, n) for method in FEES for n in SIZES]
    agreement = {e: groups(e, "ordinary")[0] for e in MAG}
    if not agreement["H"] == agreement["L"] == F(25, 32):
        raise ArithmeticError("Agreement mismatch")
    upper = controls["oracle"]
    if any(row["future"][e]["net"] > upper[e]["net"] for e in MAG for row in rows):
        raise ArithmeticError("Oracle exceeded")
    # Equal B prior and equal positive reports isolate the value of a fresh probe.
    example = {}
    for e in MAG:
        t = observation(e, "ordinary")[1, 1, None][1]
        example[e] = {
            "posteriorT": t,
            "priorB": HALF,
            "grossInspectionGain": abs(t) / 2,
            "netInspectionGain": abs(t) / 2 - COST,
            "buy": decision(HALF, t)[0],
            "buyAtPriorThreeQuarters": decision(F(3, 4), t)[0],
        }
    summary = {
        "ordinaryAgreement": agreement,
        "ordinaryIdentical": all(
            p == observation("L", "ordinary")[key][0]
            for key, (p, _) in observation("H", "ordinary").items()
        ),
        "ordinaryNoGain": all(
            row["future"]["mean"]["gain"] == 0 and row["environmentMAP"]["mean"] == HALF
            for row in rows
            if row["method"] == "ordinary"
        ),
        "positivePair": example,
        "meanOracleGain": upper["mean"]["gain"],
        "comparison": [
            {
                "method": r["method"],
                "tools": r["tools"],
                "map": r["environmentMAP"]["mean"],
                "fee": r["fee"],
                **{
                    k: r["future"]["mean"][k]
                    for k in ("hit", "buy", "net", "gain", "payback")
                },
            }
            for r in rows
        ],
    }
    return {
        "summary": summary,
        "costPerEvent": COST,
        "observations": distribution,
        "controls": controls,
        "rows": rows,
        "note": (
            "Exact fractions. MAP is for identifying the environment only. Decisions use the posterior mixture and ordinary test reports. "
            "fixed, lost, answerDiff, inspectionDiff and gain compare with no training on matched fresh questions. "
            "net subtracts test inspections. fee is the initial training cost. Total gain after Q questions is Q times gain minus fee. "
            "payback counts questions to cover that fee, null means no finite recovery. Controls pay no training fee."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, default=str, separators=(",", ":"), allow_nan=False
        )
    )
