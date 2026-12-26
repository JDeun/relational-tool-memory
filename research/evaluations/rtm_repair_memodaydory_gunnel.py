"""GUNNEL. Finite-bit input memory for one optional check after a paired observation."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import prod

import rtm_repair_memodaydory_bitt as b
import rtm_repair_memodaydory_towline as t


def history_denominator(modes):
    # Uniform state, past S and C, independent flips, current S.
    k = len(modes)
    return 2 ** (k + 1) * 32**k * 8 ** (k + 1) * 4**k


def histories(modes, twice_rho):
    """Joint masses of (past S, past C, current S, current state) in BITT order."""
    states = tuple(product((0, 1), repeat=len(modes) + 1))
    signals = tuple(product((0, 1), repeat=len(modes)))
    transitions = [
        [prod(7 if i == j else 1 for i, j in zip(old, new)) for old in states]
        for new in states
    ]
    for s in signals:
        emissions = [b.emission(modes, state, s, twice_rho) for state in states]
        for c in signals:
            past = [
                w
                * prod(
                    e[f"C{m}"] if bit else 8 - e[f"C{m}"] for m, bit in zip(modes, c)
                )
                for w, e in zip(b.posterior(s), emissions)
            ]
            prior = [sum(x * y for x, y in zip(past, row)) for row in transitions]
            for current in signals:
                pi = tuple(x * y for x, y in zip(prior, b.posterior(current)))
                yield s, c, current, pi


def quantize(x, total, bits):
    return (2 * x * (2**bits - 1) + total) // (2 * total)


def encode(method, bits, a, d, forecast):
    half = bits // 2
    if method == "marginals":
        return quantize(a, 8, half), quantize(d, 8, half)
    if method == "anchor":
        return (quantize(a, 8, half),) + encode("forecast", half, a, d, forecast)
    if method != "forecast":
        raise ValueError(method)
    width, extra = divmod(bits, len(forecast) - 1)
    total = sum(forecast)
    return tuple(
        quantize(x, total, width + (i < extra)) for i, x in enumerate(forecast[:-1])
    )


def policy_count(modes):
    n = 2 ** len(modes)
    return n + (len(modes) + 1) * n * n


def policy_code(choice, answers, n):
    if choice == 0:
        return answers[0]
    return n + (choice - 1) * n * n + n * answers[0] + answers[1]


def plan(weights):
    """Net values in units of 1/32 per mass, and canonical optimal policy."""
    gross, commands = t.returns(weights)
    cost = sum(weights[0])
    net = (gross[0], *(v - cost for v in gross[1:]))
    choice = net.index(max(net))
    return net, policy_code(choice, commands[choice], len(weights[0]))


def score_pool(group):
    """Summing equal-mass cases implements the mean-q decoder by linearity."""
    pooled = [tuple(map(sum, zip(*row))) for row in zip(*(w for _, w, _, _ in group))]
    net, code = plan(pooled)
    choice = net.index(max(net))
    mass = sum(pooled[0])
    fixed = sum(values[choice] for _, _, values, _ in group)
    ideal = sum(max(values) for _, _, values, _ in group)
    if not ideal >= fixed >= net[choice]:
        raise ArithmeticError("Negative regret")
    return code, (
        net[choice],
        ideal - fixed,
        fixed - net[choice],
        mass if choice else 0,
    )


def summarize(totals, normalizer, ideal):
    gain, selection, readout, checked = totals
    if gain + selection + readout != ideal or not 0 <= checked <= normalizer:
        raise ArithmeticError("Invalid utility or check mass")
    return {
        "net": str(Fraction(gain, 32 * normalizer)),
        "selectionLoss": str(Fraction(selection, 32 * normalizer)),
        "readoutLoss": str(Fraction(readout, 32 * normalizer)),
        "loss": str(Fraction(selection + readout, 32 * normalizer)),
        "checkRate": str(Fraction(checked, normalizer)),
    }


def evaluate(modes, twice_rho):
    size = policy_count(modes)
    totals = {
        (bits, method): [0] * 4
        for bits in (4, 6)
        for method in ("marginals", "forecast", "anchor", "policy")
        if method != "policy" or size <= 2**bits
    }
    ideal = checked = history_mass = count = 0
    examples = {}
    for s, c, current, pi in histories(modes, twice_rho):
        count += 1
        history_mass += sum(pi)
        before, probes = b.matrices(modes, current, twice_rho, pi)
        rows = [before, *[r for pair in probes.values() for r in pair]]
        cases = []
        for a, d in product(range(1, 8), repeat=2):
            q = ((8 - a) * (8 - d), (8 - a) * d, a * (8 - d), a * d)
            weights = tuple(b.apply(row, q) for row in rows)
            values, code = plan(weights)
            cases.append(((a, d), weights, values, code))
            ideal += max(values)
            if max(values) > values[0]:
                checked += sum(weights[0])

        for (bits, method), sums in totals.items():
            pools = defaultdict(list)
            for case in cases:
                ab, weights, _, code = case
                key = (
                    code
                    if method == "policy"
                    else encode(method, bits, *ab, weights[0])
                )
                pools[key].append(case)
            if len(pools) > 2**bits:
                raise ArithmeticError("Code overflow")
            for key, group in pools.items():
                chosen, scores = score_pool(group)
                if method == "policy" and (chosen != key or scores[1] or scores[2]):
                    raise ArithmeticError("Policy changed on pooling")
                for i, value in enumerate(scores):
                    sums[i] += value
                for label, loss in zip(("selection", "readout"), scores[1:3]):
                    if loss and label not in examples:
                        examples[label] = {
                            "history": [s, c, current],
                            "method": method,
                            "bits": bits,
                            "key": key,
                            "abAndFullCode": [[*ab, code] for ab, _, _, code in group],
                            "pooledCode": chosen,
                            "lossInPool": str(
                                Fraction(loss, 32 * len(group) * sum(group[0][1][0]))
                            ),
                        }
    if history_mass != history_denominator(modes) or count != 8 ** len(modes):
        raise ArithmeticError("Invalid history total")
    normalizer = history_mass * 8 * 64 * 49
    return {
        "request": "joint" if len(modes) == 2 else f"single{modes[0]}",
        "rho": str(Fraction(twice_rho, 2)),
        "histories": count,
        "historyMass": str(Fraction(history_mass, history_denominator(modes))),
        "policyCount": size,
        "policyBits": (size - 1).bit_length(),
        "full": summarize((ideal, 0, 0, checked), normalizer, ideal),
        "budgets": {
            str(bits): {
                method: summarize(stats, normalizer, ideal)
                for (budget, method), stats in totals.items()
                if bits == budget
            }
            for bits in (4, 6)
        },
        "examples": examples,
    }


def run():
    return {
        "experiment": "GUNNEL",
        "cost": "1/32",
        "grid": "a,b in eighths, numerators 1 through 7 independently uniform",
        "historyOrder": ["pastS", "pastC", "currentS"],
        "policyOrder": "Stop by answer, then requested C in mode order, then D. Answer pairs in binary order by outcome 0,1. Zero based.",
        "results": [
            evaluate(modes, rho) for modes in ((0,), (1,), (0, 1)) for rho in range(3)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
