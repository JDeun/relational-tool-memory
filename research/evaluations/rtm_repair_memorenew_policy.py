"""R7590. Split eight checks across two eras. Decide whether to prefer one source."""

from math import comb, gcd

import numpy as np
import rtm_repair_memosigned_policy as prior

io, PINS, RATES = prior.io, prior.PINS, prior.RATES
REG = "91989f6fa60ec82f4ec8b902067b784b693e976a"
METHODS = (
    "selective",
    "matched random",
    "always",
    "past",
    "recent",
    "pool",
    "hidden",
    "vector",
    "external",
    "direct",
    "hard cosine",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorenew-{label}.json"


DEST = file(7590, "policy")


def pmf():
    def law(k):
        return np.array(
            [comb(2, j) * k**j * (20 - k) ** (2 - j) for j in range(3)], np.int64
        )

    weights = np.zeros((5, 2, 3, 3, 3, 3), np.int64)
    for j, (l, r) in enumerate(np.rint(20 * RATES).astype(int)):
        old = np.outer(law(l), law(r))
        weights[j, 0] = old[:, :, None, None] * old
        weights[j, 1] = old[:, :, None, None] * old.T
    np.testing.assert_array_equal(weights.sum((2, 3, 4, 5)), 20**8)
    return weights


def rule(mass):
    def sign(i):
        return 1 if i > 0 else 2 if i < 0 else 0

    rates = np.rint(20 * RATES).astype(int)
    num = np.zeros((3,) * 4, np.int64)
    denom = np.zeros_like(num)
    freq = np.zeros_like(num)
    for (p, q), (old, flip) in zip(rates, mass, strict=True):
        num += 20 * (q - p) * (3 * old - flip)
        denom += (20 * (p + q) - 2 * p * q) * (3 * old + flip)
        freq += 3 * old + flip
    eligible = num != 0
    use = 4 * abs(num) >= denom
    n, d = int(freq[use].sum()), int(freq[eligible].sum())
    factor = gcd(n, d)
    plan = np.zeros((*num.shape, 7), np.int8)
    for key in np.ndindex(num.shape):
        a, b, c, e = key
        s = sign(num[key])
        if s != (sign(e - c) or sign(b - a)):
            raise ValueError("Unexpected posterior direction")
        # Randomized policy stored as a sign and one independent rational coin.
        plan[key] = [
            s if use[key] else 0,
            s,
            s,
            sign(b - a),
            sign(e - c),
            sign(b + e - a - c),
            0,
        ]
    return {
        "belief": num / denom,
        "plan": plan,
        "coin": np.array([n // factor, d // factor]),
        "matched": np.array(n / d),
        "freq": freq,
    }


def policy(x):
    if not np.array_equal(x["rates"], RATES) or not np.array_equal(
        x["methods"], prior.METHODS
    ):
        raise ValueError("Unexpected source panel")
    table = prior.rerun()
    np.testing.assert_array_equal(table, x["actualReruns"])
    mass = pmf()
    return dict(
        paths=x["paths"],
        groups=x["groups"],
        rates=RATES,
        mass=mass,
        actualReruns=table,
        methods=np.array(METHODS),
        **rule(mass),
    )


def report():
    return {
        "run": 7590,
        "registration": REG,
        "sources": [PINS[7584]],
        "layout": "Two checks per source per era. Count axes old first, old last, recent first, recent last. The matched sign is used with probability coin[0]/coin[1]. Paths unchanged from R7584.",
    }, policy(io.load(prior.DEST, PINS[7584]))


if __name__ == "__main__":
    io.save(DEST, *report())
