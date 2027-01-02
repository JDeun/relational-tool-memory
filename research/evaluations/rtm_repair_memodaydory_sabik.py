"""SABIK. Price an independent, controlled probe of transient error location."""

import json
from fractions import Fraction as Q
from math import comb

import rtm_repair_memodaydory_mirach as m
import rtm_repair_memodaydory_zenith as z

# Success numerators under P and R. The suffix is the forced sign.
rates = {"S_U": (46, 46), "T_U": (49, 46), "T_D": (37, 40)}
COUNTS = (0, 1, 4, 8, 16, 32)


def bins(action, n):
    """Integer P and R likelihoods of a probe count, each summing to 50**n."""
    return [
        tuple(comb(n, k) * x**k * (50 - x) ** (n - k) for x in rates[action])
        for k in range(n + 1)
    ]


def payoff(book, pairs, p, r):
    """Return unnormalized target hits and F net for a single pair of weights.

    Divide hits by (p+r) times one world's total word mass. Net also needs
    division by 128 * book.mass. The target episode has fresh latent causes.
    """
    hits = net = 0
    for (pu, pd), (ru, rd) in pairs:
        u, d = p * pu + r * ru, p * pd + r * rd
        hits += max(u, d)
        row = book.raw(Q(u, u + d))
        net += u * row[3] + d * row[7]
    return hits, net


def first_use(n, gain):
    """First integer number of uses yielding strictly positive total benefit."""
    return Q(n, 128) // gain + 1 if gain > 0 else None


def evaluate(book, data, likelihoods):
    den = sum(p + r for p, r in likelihoods)
    if 2 * sum(p for p, _ in likelihoods) != den:
        raise ArithmeticError("asymmetric priors")
    result = {"explanation": Q(sum(max(p, r) for p, r in likelihoods), den)}
    for t in ("now", "next"):
        pairs = list(zip(data["P"][t], data["R"][t], strict=True))
        if any(sum(a) != sum(b) for a, b in pairs):
            raise ArithmeticError("unequal passive words")
        mass = den * sum(sum(a) for a, _ in pairs)
        cause = net = 0
        for p, r in likelihoods:
            h, v = payoff(book, pairs, p, r)
            cause += h
            net += v
        result[t] = {"cause": Q(cause, mass), "net": Q(net, mass * 128 * book.mass)}
    return result


def study():
    book = z.compile_book()
    data = m.laws(8)
    base = evaluate(book, data, [(1, 1)])
    oracle = evaluate(book, data, [(1, 0), (0, 1)])
    result = {"oracle": oracle}
    for action in rates:
        result[action] = {}
        for n in COUNTS:
            likelihoods = bins(action, n)
            if sum(p for p, _ in likelihoods) != 50**n:
                raise ArithmeticError("probe mass")
            row = evaluate(book, data, likelihoods)
            if action == "S_U" and row != base:
                raise ArithmeticError("nominal control leaked information")
            row["cost"] = Q(n, 128)
            for t in ("now", "next"):
                for key in ("cause", "net"):
                    if not base[t][key] <= row[t][key] <= oracle[t][key]:
                        raise ArithmeticError("unexpected information value")
                gain = row[t]["net"] - base[t]["net"]
                row[t].update(
                    gain_mu=gain * 10**6,
                    gap_mu=(oracle[t]["net"] - row[t]["net"]) * 10**6,
                    first_use=first_use(n, gain),
                )
            result[action][n] = row
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
