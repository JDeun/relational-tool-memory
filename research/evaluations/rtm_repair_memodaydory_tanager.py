"""TANAGER. Exact decisions with pairwise-independent hidden signs."""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, prod

SIGNS = (1, -1)
TRUTHS = tuple(product(SIGNS, repeat=3))
SIZES = (3, 3, 1)
RATES = (Q(3, 4), Q(3, 4), Q(5, 8))
FEE = Q(1, 64)
NAMES = ("A", "B", "C")


def prior(rho):
    if not -1 <= rho <= 1:
        raise ValueError("invalid parity mean")
    # P(A=a,B=b)=1/4. Given a,b, c fixes the noise sign to abc.
    return {s: Q(1 + rho * prod(s), 8) for s in TRUTHS}


def marginals(rho):
    law = prior(rho)
    if sum(law.values()) != 1 or sum(prod(s) * p for s, p in law.items()) != rho:
        raise ArithmeticError("invalid sign law")
    result = {}
    for size in (1, 2):
        for indices in combinations(range(3), size):
            row = []
            for target in product(SIGNS, repeat=size):
                value = sum(
                    p for s, p in law.items() if tuple(s[i] for i in indices) == target
                )
                if value != Q(1, 2**size):
                    raise ArithmeticError("nonuniform marginal")
                row.append(value)
            result["".join(NAMES[i] for i in indices)] = row
    return result


def likelihood(n, k, rate, truth):
    p = rate if truth == 1 else 1 - rate
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def evidence(rho, counts):
    law = prior(rho)
    local = [
        {s: likelihood(n, k, r, s) for s in SIGNS}
        for n, k, r in zip(SIZES, counts, RATES, strict=True)
    ]
    joint = {
        s: p * prod(col[x] for col, x in zip(local, s, strict=True))
        for s, p in law.items()
    }
    individual = [(r[1] - r[-1]) / (r[1] + r[-1]) for r in local]
    expected = posterior(individual, rho)
    if means(joint) != expected:
        raise ArithmeticError("closed form failed")
    return joint


def posterior(local, rho):
    z = 1 + rho * prod(local)
    if z <= 0:
        raise ValueError("zero likelihood")
    return tuple(
        (local[i] + rho * local[(i + 1) % 3] * local[(i + 2) % 3]) / z for i in range(3)
    )


def means(joint):
    z = sum(joint.values())
    return tuple(sum(s[i] * p for s, p in joint.items()) / z for i in range(3))


def predict(joint):
    return tuple(1 if x >= 0 else -1 for x in means(joint))


def mode(joint):
    # Positive before negative, in A, B, C order for ties.
    return max(TRUTHS, key=lambda s: joint[s])


def branch(joint, index, report):
    rate = RATES[index]
    return {s: p * (rate if s[index] == report else 1 - rate) for s, p in joint.items()}


def expected_hits(joint):
    # Optimal unnormalized mean individual accuracy.
    return sum(joint.values()) * (3 + sum(map(abs, means(joint)))) / 6


def plan(joint, fee=FEE):
    """Commit the request before observing any possible extra report."""
    best, action = expected_hits(joint), None
    for index in range(3):
        value = sum(expected_hits(branch(joint, index, r)) for r in SIGNS)
        net = value - fee * sum(joint.values())
        if net > best:
            best, action = net, index
    if action is None:
        return None, {None: predict(joint)}, best
    answers = {r: predict(branch(joint, action, r)) for r in SIGNS}
    return action, answers, best


def add(total, truth, decision, mass, baseline):
    for i, key in enumerate(NAMES):
        total[key] += mass * (truth[i] == decision[i])
    total["joint"] += mass * (truth == decision)
    old = truth[2] == baseline[2]
    new = truth[2] == decision[2]
    total["C_fix"] += mass * (new and not old)
    total["C_loss"] += mass * (old and not new)


def evaluate(rho):
    cases = ("known", "independent", "opposite")
    fields = (*NAMES, "joint", "C_fix", "C_loss", "ask_A", "ask_B", "ask_C")
    totals = {
        name + suffix: dict.fromkeys(fields, Q(0))
        for name in cases
        for suffix in ("", "_mode", "_probe")
    }
    requests = {name: [] for name in cases}
    check = mass = Q(0)
    for counts in product(*(range(n + 1) for n in SIZES)):
        models = {
            name: evidence(r, counts)
            for name, r in zip(cases, (rho, Q(0), -rho), strict=True)
        }
        actual = models["known"]
        baseline = predict(models["independent"])
        mass += sum(actual.values())
        for name, assumed in models.items():
            individual, common = predict(assumed), mode(assumed)
            action, answers, value = plan(assumed)
            if name == "known":
                check += value
            if action is not None:
                requests[name].append((counts, NAMES[action]))
                totals[name + "_probe"]["ask_" + NAMES[action]] += sum(actual.values())
            # Integrate the actual law, including misspecified decisions.
            for truth, p in actual.items():
                add(totals[name], truth, individual, p, baseline)
                add(totals[name + "_mode"], truth, common, p, baseline)
            for report, answer in answers.items():
                events = actual if action is None else branch(actual, action, report)
                for truth, p in events.items():
                    add(totals[name + "_probe"], truth, answer, p, baseline)
    if mass != 1:
        raise ArithmeticError("missing observation cells")
    for row in totals.values():
        row["mean"] = sum(row[k] for k in NAMES) / 3
        row["requests"] = sum(row["ask_" + k] for k in NAMES)
        row["net"] = row["mean"] - FEE * row["requests"]
        if row["C"] != totals["independent"]["C"] + row["C_fix"] - row["C_loss"]:
            raise ArithmeticError("C accounting")
    if (
        check != totals["known_probe"]["net"]
        or max(x["net"] for x in totals.values()) != check
    ):
        raise ArithmeticError("policy and outcome integration disagree")
    return {
        "marginals": marginals(rho),
        "scores": totals,
        "requests_by_count": requests,
        "probe_gain": check - totals["known"]["mean"],
    }


if __name__ == "__main__":
    report = {
        "fee": FEE,
        "sizes": SIZES,
        "rates": RATES,
        "scope": "C fixes and losses compare with independent no-probe choices. Suffix mode maximizes joint accuracy. Suffix probe optimizes mean hit minus the check fee under the assumed law.",
        "cases": {str(r): evaluate(r) for r in (Q(0), Q(3, 4), Q(-3, 4))},
    }
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), default=str))
