"""CATBOAT. Population calibration, exact binary breakpoints and paid source access."""

import json
from fractions import Fraction as F
from itertools import pairwise, product
from typing import NamedTuple

TASKS = ("OR", "XOR")
SOURCES = ("L", "H")
LAWS = {
    "L": tuple(F(i, 3) for i in (1, 1, 1, 0)),
    "H": tuple(F(i, 3) for i in (2, 0, 0, 1)),
}
INDEPENDENT = tuple(F(i, 9) for i in (4, 2, 2, 1))
COST = F(1, 24)


class Row(NamedTuple):
    task: str
    source: str
    seen: int
    direct: F
    memory: F
    mean: F  # Conditional signed outcome. Available to population scoring only.


def sign(task, bits):
    if task == "OR":
        return 1 if bits else -1
    if task == "XOR":
        return 1 if bits in (1, 2) else -1
    raise ValueError("Unknown question")


def score(task, seen, law):
    # Under the uniform truth prior every observed pair is equiprobable.
    return sum(p * sign(task, seen ^ e) for e, p in enumerate(law))


def population(rho):
    if not 0 <= rho <= 1:
        raise ValueError("Invalid transfer probability")
    rows = []
    for task, source, seen in product(TASKS, SOURCES, range(4)):
        memory = score(task, seen, LAWS[source])
        other = score(task, seen, LAWS["H" if source == "L" else "L"])
        rows.append(
            Row(
                task,
                source,
                seen,
                score(task, seen, INDEPENDENT),
                memory,
                rho * memory + (1 - rho) * other,
            )
        )
    return rows


def clip(t):
    return min(F(1), max(F(0), t))


def mixed(row, a):
    return row.direct + a * (row.memory - row.direct)


def least_squares(rows):
    numerator = sum((r.mean - r.direct) * (r.memory - r.direct) for r in rows)
    denominator = sum((r.memory - r.direct) ** 2 for r in rows)
    return clip(numerator / denominator) if denominator else F(0)


def hit(x, mean):
    # Exactly zero is negative, including at a breakpoint.
    return (1 + (mean if x > 0 else -mean)) / 2


def candidates(rows):
    cuts = {F(0), F(1)}
    for r in rows:
        if r.memory != r.direct:
            a = r.direct / (r.direct - r.memory)
            if 0 < a < 1:
                cuts.add(a)
    mids = {(a + b) / 2 for a, b in pairwise(sorted(cuts))}
    return sorted(cuts | mids)


def binary_opt(rows):
    # An open interval can lack a smallest maximizer. Use its midpoint
    # as a representative, breaking ties among representatives by smaller alpha.
    return max(
        candidates(rows), key=lambda a: sum(hit(mixed(r, a), r.mean) for r in rows)
    )


def metrics(rows, rule):
    correct = loss = zeros = F(0)
    for r in rows:
        x = rule(r)
        correct += hit(x, r.mean)
        loss += 1 - 2 * x * r.mean + x * x
        zeros += int(x == 0)
    n = len(rows)
    return {"accuracy": correct / n, "mse": loss / n, "ties": zeros / n}


def groups(rows, key):
    bins = {}
    for r in rows:
        bins.setdefault(key(r), []).append(r)
    return bins


def fit(rows, key, opt):
    coefs = {k: opt(part) for k, part in groups(rows, key).items()}

    def rule(r):
        return mixed(r, coefs[key(r)])

    return {
        "alpha": coefs,
        "overall": metrics(rows, rule),
        **{
            task: metrics(part, rule)
            for task, part in groups(rows, lambda r: r.task).items()
        },
    }


def panel(rho):
    rows = population(rho)

    def common(_):
        return "all"

    def task(r):
        return r.task

    data = {
        "direct": fit(rows, common, lambda _: F(0)),
        "trust": fit(rows, common, lambda _: F(1)),
        "common": fit(rows, common, least_squares),
        "byTask": fit(rows, task, least_squares),
        "byMagnitude": fit(rows, lambda r: str(abs(r.direct)), least_squares),
        "bySource": fit(rows, lambda r: r.source, least_squares),
        "binary": fit(rows, common, binary_opt),
        "binaryByTask": fit(rows, task, binary_opt),
    }
    expected = clip((9 * rho - 4) / 5)
    for name in ("common", "byTask", "byMagnitude"):
        if set(data[name]["alpha"].values()) != {expected}:
            raise ArithmeticError("Unexpected least squares solution")
    if data["bySource"]["alpha"] != {
        "L": clip(3 * rho - 2),
        "H": clip((3 * rho - 1) / 2),
    }:
        raise ArithmeticError("Unexpected source coefficients")
    baseline = data["direct"]["overall"]
    # Independent sign-switch check. At 1/4 only one parity flips for XOR.
    for name in ("common", "binary"):
        a = data[name]["alpha"]["all"]
        gain = F(0)
        if a >= F(1, 4):
            gain = (2 * rho - 1) / 48 + (4 * rho - 3) / (24 if a == F(1, 4) else 12)
        if data[name]["overall"]["accuracy"] != baseline["accuracy"] + gain:
            raise ArithmeticError("Breakpoint disagreement")
    return data


def lookup(rho, cost):
    """Access decision uses only task and observed bits. Source is revealed on payment."""
    bins = groups(population(rho), lambda r: (r.task, r.seen))
    gains = {}
    total = dict.fromkeys(("never", "always", "selective"), F(0))
    paid = total.copy()
    for (task, seen), rows in bins.items():
        prior = sum(r.mean for r in rows) / len(rows)
        no = hit(prior, prior)
        yes = sum(hit(r.mean, r.mean) for r in rows) / len(rows)
        if no != sum(hit(r.direct, r.mean) for r in rows) / len(rows):
            raise ArithmeticError("Direct action is not optimal without the source")
        gain = yes - no
        gains[f"{task}-{seen:02b}"] = gain
        for name, use in (
            ("never", False),
            ("always", True),
            ("selective", gain > cost),
        ):
            total[name] += (yes if use else no) / len(bins)
            paid[name] += F(int(use), len(bins))
    return {
        "rho": rho,
        "cost": cost,
        "conditionalGains": gains,
        "policies": {
            name: {
                "accuracy": acc,
                "rate": paid[name],
                "expense": cost * paid[name],
                "net": acc - cost * paid[name],
            }
            for name, acc in total.items()
        },
    }


def report():
    grid = {str(F(i, 72)): panel(F(i, 72)) for i in range(73)}
    losses = [
        k
        for k, p in grid.items()
        if p["common"]["overall"]["mse"] < p["direct"]["overall"]["mse"]
        and p["common"]["overall"]["accuracy"] < p["direct"]["overall"]["accuracy"]
    ]
    return {
        "grid": grid,
        "strictTradeoff": losses,
        "representatives": candidates(population(F(0))),
        "zeroPositive": False,
        "lookup": lookup(F(2, 3), COST),
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, default=str))
