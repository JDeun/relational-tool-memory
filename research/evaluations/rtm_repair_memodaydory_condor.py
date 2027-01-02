"""CONDOR. Exact amortization of forced calibration and online reports."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

import rtm_repair_memodaydory_blackcap as b

DEVICES = ((Q(3, 5), Q(2, 3), Q(4, 5)), (Q(1, 3), Q(5, 6), Q(3, 5)))
FEE = Q(1, 64)
USES = (1, 4, 16, 64, 256, 1024)
METRICS = ("hit", "probes", "net", "T", "A", "B", "mixed")


def count(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def training(devices, a, c):
    rows = [
        tuple(count(a, i, u) * count(c, j, 1 - v) for _, u, v in devices)
        for i, j in product(range(a + 1), range(c + 1))
    ]
    if any(sum(col) != 1 for col in zip(*rows, strict=True)):
        raise ArithmeticError("invalid calibration law")
    return rows


def policy(worlds, weights, n, budget, fee):
    # A single calibration result is shared. No deployment observation
    # enters the posterior for another tool.
    solve = b.planner(worlds, "adaptive", fee)
    paths = []
    total = Q(0)
    for k in range(n + 1):
        base = b.prior(worlds, n, k)
        state = tuple(
            m * len(weights) * weights[label[0]] / sum(weights)
            for label, pair in zip(
                worlds, zip(base[::2], base[1::2], strict=True), strict=True
            )
            for m in pair
        )
        total += sum(state)
        paths.append(solve(state, budget))
    solve.cache_clear()
    if total != 1:
        raise ArithmeticError("invalid current report law")
    return [tree for _, tree in paths], (1 + sum(v for v, _ in paths)) / 2


def evaluate(devices, a, c, n, budget, fee):
    worlds = {
        (i, j): world
        for i, env in enumerate(devices)
        for j, world in b.devices(env).items()
    }
    result = {key: dict.fromkeys(METRICS, Q(0)) for key in worlds}
    expected = Q(0)
    for weights in training(devices, a, c):
        trees, value = policy(worlds, weights, n, budget, fee)
        expected += value * sum(weights) / len(devices)
        for key, world in worlds.items():
            row = b.check_world(world, trees, n, fee)
            for metric in METRICS:
                result[key][metric] += weights[key[0]] * row[metric]
    avg = {k: sum(row[k] for row in result.values()) / len(result) for k in METRICS}
    if avg["net"] != expected or expected != avg["hit"] - avg["probes"] * fee:
        raise ArithmeticError("policy evaluation mismatch")
    return {
        "A_train": a,
        "B_train": c,
        "training_cost": (a + c) * fee,
        "mean": avg,
        "online_cost": avg["probes"] * fee,
        "by_world": {f"{i}/{j}": x for (i, j), x in result.items()},
    }


def first_strict(gain, cost):
    if gain <= 0:
        return None
    n = cost // gain + 1
    if not ((n - 1) * gain <= cost < n * gain):
        raise ArithmeticError("incorrect integer break-even")
    return n


def adjusted(row, n):
    return row["mean"]["net"] - row["training_cost"] / n


def choose(rows, n):
    key = max(
        rows,
        key=lambda k: (
            adjusted(rows[k], n),
            -rows[k]["A_train"] - rows[k]["B_train"],
            -rows[k]["A_train"],
        ),
    )
    nets = {k: adjusted(row, n) for k, row in rows.items()}
    return {
        "best": key,
        "net": nets[key],
        "gain": nets[key] - nets["0/0"],
        "ties": [k for k, v in nets.items() if v == nets[key]],
        "all_net": nets,
    }


def compare(rows):
    base = rows["0/0"]["mean"]["net"]
    for row in rows.values():
        diff = row["mean"]["net"] - base
        if diff < 0:
            raise ArithmeticError("free information harmed optimal payoff")
        row["gain_before_training"] = diff
        row["first_strict"] = first_strict(diff, row["training_cost"])
    earliest = min(
        (r["first_strict"] for r in rows.values() if r["first_strict"] is not None),
        default=None,
    )
    boundary = {}
    if earliest is not None:
        boundary = {str(n): choose(rows, n) for n in (earliest - 1, earliest) if n}
        if boundary[str(earliest)]["gain"] <= 0 or (
            earliest > 1 and boundary[str(earliest - 1)]["gain"] > 0
        ):
            raise ArithmeticError("incorrect best-plan threshold")
    return {
        "rows": rows,
        "by_uses": {str(n): choose(rows, n) for n in USES},
        "first_strict": earliest,
        "boundary": boundary,
    }


def main():
    rows = {
        f"{a}/{c}": evaluate(DEVICES, a, c, 5, 2, FEE)
        for a, c in product(range(3), repeat=2)
    }
    return {
        "fee": FEE,
        "devices": DEVICES,
        "scope": "A/B keys count forced calibration reports. Row net charges online probes only. By-use net also charges calibration once across all uses. World keys denote device and prior/rate flip bits. Probes and hit include agreements.",
        **compare(rows),
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, default=str))
