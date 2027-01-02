"""RICE. Three moments suffice for one downstream action and a coherent answer."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import lcm, prod

import rtm_repair_memodaydory_wheat as w

BITS = (-1, 1)
TRIPLES = tuple(product(BITS, repeat=3))
QUESTIONS = tuple(product(TRIPLES, repeat=2))
ANSWERS = tuple(product(BITS, repeat=2))
ACTIONS = (0, 1, -1)
DEN = 8 * 4 * 16**3 * 128


def likelihood(v, x, y):
    u, v, t = v
    return (8 + 3 * u * x) * (8 + 2 * v * y) * (8 + 2 * t * x * y)


def mean_num(theta, x, y, u, s):
    r, b, c = theta
    return 3 * (x + y) + 4 * r * (x - y) + 2 * b + 5 * c * u * x * s


def latent_mass(h, law, theta):
    return prod(
        (1 + Q(3, 4) * a * b * p) / 2 for a, b, p in zip(h, theta, law, strict=True)
    )


def coefficients(h, v, x, y, s):
    """128 times P(D=+ | X,Y,H,U,s), affine in the three correlations."""
    r, b, c = h
    return (64 + 12 * (x + y), 12 * r * (x - y), 6 * b, 15 * c * v[0] * x * s)


def vector(law):
    z = lcm(*(Q(k).denominator for k in law))
    if len(law) != 3 or any(abs(x) > 1 for x in law):
        raise ValueError("three valid correlations required")
    return z, *(int(z * x) for x in law)


def linear(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


@cache
def setup(h, v):
    base = tuple(128 * likelihood(v, x, y) for x, y in ANSWERS)
    coefs = tuple(
        tuple(
            tuple(likelihood(v, x, y) * a for a in coefficients(h, v, x, y, s))
            for x, y in ANSWERS
        )
        for s in ACTIONS[1:]
    )
    return base, coefs


def masses(par, terms):
    base, coefs = terms
    whole = tuple(x * par[0] for x in base)
    arms = [(whole,)]
    for vals in coefs:
        high = tuple(linear(par, t) for t in vals)
        arms.append((tuple(a - b for a, b in zip(whole, high, strict=True)), high))
    return arms


def decide(arms):
    fee = sum(arms[0][0]) // 64
    values = [
        sum(max(b) for b in branches) - (fee if a else 0)
        for a, branches in enumerate(arms)
    ]
    action = values.index(max(values))
    return action, tuple(row.index(max(row)) for row in arms[action])


@cache
def policy(law):
    par = vector(law)
    return tuple(decide(masses(par, setup(h, v))) for h, v in QUESTIONS)


@cache
def grade(law, plan):
    par = vector(law)
    hits = calls = reverse = mass = 0
    for (h, v), (a, ids) in zip(QUESTIONS, plan, strict=True):
        arms = masses(par, setup(h, v))
        n = sum(arms[0][0])
        hits += sum(t[i] for t, i in zip(arms[a], ids, strict=True))
        calls += n * int(a > 0)
        reverse += n * int(a == 2)
        mass += n
    if mass != DEN * par[0]:
        raise ArithmeticError("joint mass changed")
    return (
        Q(hits, mass),
        Q(calls, mass),
        Q(reverse, mass),
        Q(64 * hits - calls, 64 * mass),
    )


def enumerate_law(law):
    checked = 0
    par = vector(law)
    for h in TRIPLES:
        weight = [latent_mass(h, law, t) for t in TRIPLES]
        if sum(weight) != 1:
            raise ArithmeticError("conditional mass mismatch")
        for v, (x, y), s in product(TRIPLES, ANSWERS, ACTIONS[1:]):
            exact = sum(
                q * (16 + mean_num(t, x, y, v[0], s)) / 32
                for q, t in zip(weight, TRIPLES, strict=True)
            )
            approx = Q(linear(par, coefficients(h, v, x, y, s)), 128 * par[0])
            if exact != approx or not 0 <= exact <= 1:
                raise ArithmeticError("moment or range error")
            checked += 1
    return {"law": law, "checked": checked, "optimum": grade(law, policy(law))}


if __name__ == "__main__":
    print(
        json.dumps([enumerate_law(law) for law in w.LAWS], sort_keys=True, default=str)
    )
