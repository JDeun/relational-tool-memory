"""PROCYON. Check minimax regret under two continuous switch-rate priors."""

import json
from fractions import Fraction as Q
from math import comb, lcm, prod

import rtm_repair_memodaydory_libration as lib
import rtm_repair_memodaydory_zenith as z

PRIORS = (Q(1, 2), Q(8))
GRID = 256


def weights(alpha, changes):
    """Integrated probability of one particular switch pattern, without multiplicity."""

    def rising(x, n):
        return prod(x + i for i in range(n))

    out = tuple(
        Q(rising(alpha, k) * rising(alpha, changes - k), rising(2 * alpha, changes))
        for k in range(changes + 1)
    )
    if sum(comb(changes, k) * p for k, p in enumerate(out)) != 1:
        raise ArithmeticError("switch probabilities")
    return out


def counts(bits):
    """Joint emission likelihoods grouped by switch count and final cause."""
    u, d = (49, 37) if bits[0] else (1, 13)
    rows = [(u, d)]
    for bit in bits[1:]:
        x, y = (49, 37) if bit else (1, 13)
        extended = [(0, 0)] * (len(rows) + 1)
        for k, (u, d) in enumerate(rows):
            a, b = extended[k]
            extended[k] = (a + x * u, b + y * d)
            extended[k + 1] = (x * d, y * u)
        rows = extended
    return rows


def cases(steps):
    law = [weights(alpha, steps - 1) for alpha in PRIORS]
    scale = lcm(*(q.denominator for row in law for q in row))
    integer = [[int(q * scale) for q in row] for row in law]
    mass = 2 * scale * 50**steps
    data = []
    for bits, u, d in lib.population(z.RATES, steps):
        rows = counts(bits)
        pair = tuple(
            tuple(
                sum(a * b for a, b in zip(w, lane, strict=True))
                for lane in zip(*rows, strict=True)
            )
            for w in integer
        )
        data.append((pair, (49, 37) if bits[-1] else (1, 13), (u, d)))
    for i in range(2):
        if sum(sum(row[0][i]) for row in data) != mass:
            raise ArithmeticError("environment mass")
    return data, mass


def mixture(pair, index, size):
    (u, d), (a, b) = pair
    x = index * u + (size - index) * a
    y = index * d + (size - index) * b
    return x, y


def price(book, data, mass, index, size):
    totals = [[0] * 5 for _ in range(2)]
    for pair, latest, six in data:
        if index == "latest":
            x, y = latest
        elif index == "six":
            x, y = six
        else:
            x, y = mixture(pair, index, size)
        row = book.raw(Q(x, x + y))
        for (u, d), sums in zip(pair, totals, strict=True):
            sums[0] += u if x >= y else d
            for k in range(4):
                sums[k + 1] += u * row[k] + d * row[k + 4]
    result = {}
    den = mass * book.mass
    for name, (correct, hit, checks, audit, net) in zip(
        ("A", "B"), totals, strict=True
    ):
        if hit - checks - audit - den != net:
            raise ArithmeticError("F cost")
        result[name] = {
            "accuracy": Q(correct, mass),
            "H": Q(hit, 128 * den),
            "checks": Q(checks, den),
            "audit": Q(audit, den),
            "net": Q(net, 128 * den),
        }
    return result


def regret(row, oracle):
    out = {}
    for key in ("A", "B"):
        loss = oracle[key]["net"] - row[key]["net"]
        if loss < 0:
            raise ArithmeticError("negative regret")
        out[key] = loss
    return out


def select(losses):
    size = len(losses) - 1
    worst = [max(row.values()) for row in losses]
    lower = [
        (i * row["A"] + (size - i) * row["B"]) / size for i, row in enumerate(losses)
    ]
    best = min(range(size + 1), key=worst.__getitem__)
    witness = max(range(size + 1), key=lower.__getitem__)
    if lower[witness] > worst[best]:
        raise ArithmeticError("inconsistent regret bounds")
    return {
        "best_index": best,
        "best_prior_A": Q(best, size),
        "worst_loss": worst[best],
        "bound_index": witness,
        "bound_prior_A": Q(witness, size),
        "lower_bound": lower[witness],
        "gap": worst[best] - lower[witness],
    }


def study():
    book = z.compile_book()
    data, mass = cases(8)
    rows = [price(book, data, mass, i, GRID) for i in range(GRID + 1)]
    oracle = {"A": rows[-1]["A"], "B": rows[0]["B"]}
    losses = [regret(row, oracle) for row in rows]
    chosen = select(losses)
    comparison = {
        "A": rows[-1],
        "B": rows[0],
        "half": rows[GRID // 2],
        "minimax": rows[chosen["best_index"]],
        "latest": price(book, data, mass, "latest", GRID),
        "six": price(book, data, mass, "six", GRID),
    }
    methods = {}
    for key, row in comparison.items():
        loss = regret(row, oracle)
        average = (
            chosen["bound_prior_A"] * loss["A"]
            + (1 - chosen["bound_prior_A"]) * loss["B"]
        )
        if average < chosen["lower_bound"]:
            raise ArithmeticError("mixture policy dominated")
        methods[key] = {**row, "loss": loss, "worst_loss": max(loss.values())}
    return {
        "study": "PROCYON",
        "steps": 8,
        "grid_denominator": GRID,
        "selection": chosen,
        "methods": methods,
        "grid_net_AB": [[row["A"]["net"], row["B"]["net"]] for row in rows],
        "common_calibration_cost": Q(8, 128),
        "units": "Grid entry i uses prior i/256 on A. Net excludes common calibration cost. Loss is environment-optimal net minus policy net. Lower bound uses the largest grid Bayes regret. Only the upper bound restricts policies to the grid.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=float, sort_keys=True, separators=(",", ":")))
