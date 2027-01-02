"""PETREL. Exact filtering when a hidden outcome selects the next sensor."""

import json
from fractions import Fraction as Q
from itertools import product

S = (-1, 1)
R = Q(5, 8)


def observe(prior, theta, a, b, rate=R):
    # posterior over the previous state -> independent new result -> reports
    joint = {y: Q() for y in S}
    for old, y in product(S, repeat=2):
        informative = a if old * theta > 0 else b
        joint[y] += prior[old] * Q(1, 2) * Q(1, 2) * (1 + y * informative * rate) / 2
    mass = sum(joint.values())
    return mass, {y: v / mass for y, v in joint.items()}


def update(m, t, a, b, rate=R):
    return rate * ((a + b) + t * m * (a - b)) / 2


def best_bit(s, t, a, b):
    return a if t * s > 0 else b


def audit(n, rate=R):
    if n < 1 or not 0 < rate < 1:
        raise ValueError("positive reliability and horizon required")
    count = reset = 0
    right = static = Q()
    for theta, start in product(S, repeat=2):
        for words in product(product(S, repeat=2), repeat=n):
            prob = Q(1, 4)
            state = {y: Q(int(y == start)) for y in S}
            m = Q(start)
            other = -m
            bit = start
            for a, b in words:
                mass, state = observe(state, theta, a, b, rate)
                prob *= mass
                m, other = (
                    update(m, theta, a, b, rate),
                    update(other, theta, a, b, rate),
                )
                bit = best_bit(bit, theta, a, b)
                if state[1] - state[-1] != m or bit * m <= 0 or mass != Q(1, 4):
                    raise ArithmeticError("filter mismatch")
            same = m == other
            if same != any(x == y for x, y in words):
                raise ArithmeticError("unexpected reset")
            reset += same
            count += 1
            right += prob * state[bit]
            static += prob * state[best_bit(start, theta, *words[-1])]
    magn = Q(1)
    for _ in range(n):
        magn = rate * (1 + magn) / 2
    if right != (1 + magn) / 2:
        raise ArithmeticError("aggregate mismatch")
    return {
        "cases": count,
        "reset": reset,
        "optimal": str(right),
        "fixed": str(static),
        "limit": str(1 / (2 - rate)),
    }


if __name__ == "__main__":
    print(json.dumps({n: audit(n) for n in range(1, 6)}, sort_keys=True))
