"""CATSHARK. Square-root Gaussian updates by one recurrent delta rule.

All arithmetic here is exact. The selected tests have rational square roots.
The identities in PROOF apply to real square roots as well.
"""

import json
from fractions import Fraction as F
from itertools import permutations, product
from math import isqrt
from typing import NamedTuple

THETA = (1, -2, 3)
FACTORS = {
    "identity": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "lower": ((2, 0, 0), (-1, 3, 0), (2, -1, 1)),
    "thin": ((1, 0, 0), (0, F(1, 1024), 0), (0, 0, 1)),
}
TRIPLES = ((3, 4, 5), (4, 3, 5), (5, 12, 13))
TARGETS = (-2, 0, 3)


def directions():
    return tuple(
        tuple(F(n * s, 3) for n, s in zip(p, signs, strict=True))
        for p in sorted(set(permutations((1, 2, 2))))
        for signs in product((-1, 1), repeat=3)
    )


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def mv(matrix, x):
    return tuple(dot(row, x) for row in matrix)


def root(value):
    value = F(value)
    if value < 0:
        raise ValueError("negative radicand")
    result = F(isqrt(value.numerator), isqrt(value.denominator))
    if result**2 != value:
        raise ValueError("irrational root outside this exact test family")
    return result


def encode(lower, theta=THETA):
    return tuple(
        tuple(map(F, (*column, t)))
        for column, t in zip(transpose(lower), theta, strict=True)
    )


def decode(state):
    *factor, theta = transpose(state)
    return mv(factor, theta), tuple(mv(factor, row) for row in factor)


def observation(lower, key, length):
    """Back substitution in L^T x = length * key for the three test priors."""
    x = [F(0)] * 3
    upper = transpose(lower)
    for i in (2, 1, 0):
        x[i] = (length * key[i] - dot(upper[i], x)) / upper[i][i]
    return tuple(x)


def gaussian(mean, covariance, x, y, sigma, remove=False):
    """Direct mean/covariance form, without a factorization or key."""
    px = mv(covariance, x)
    sign = -1 if remove else 1
    denom = sigma**2 + sign * dot(x, px)
    if sigma <= 0 or denom <= 0:
        raise ValueError("invalid observation or downdate")
    gain = tuple(sign * v / denom for v in px)
    residual = y - dot(mean, x)
    new_mean = tuple(m + g * residual for m, g in zip(mean, gain, strict=True))
    new_cov = tuple(
        tuple(c - g * v for c, v in zip(row, px, strict=True))
        for row, g in zip(covariance, gain, strict=True)
    )
    return new_mean, new_cov


class Rule(NamedTuple):
    key: tuple
    beta: F
    value: tuple


def rule(state, x, y, sigma, remove=False):
    """Uses only the current factor and this record, including for removal."""
    if sigma <= 0:
        raise ValueError("noise scale must be positive")
    z = mv([row[:-1] for row in state], x)
    square = dot(z, z)
    if not square:
        return None
    d2 = sigma**2 - square if remove else sigma**2 + square
    if d2 <= 0:
        raise ValueError("not a valid inverse")
    length, d = root(square), root(d2)
    key = tuple(v / length for v in z)
    value = (0, 0, 0, (d + sigma) * y / (sigma * length))
    return Rule(key, 1 - sigma / d, value)


def apply(state, update):
    if update is None:
        return state
    key, beta, value = update
    old = mv(transpose(state), key)
    delta = tuple(beta * (v - r) for v, r in zip(value, old, strict=True))
    return tuple(
        tuple(c + k * q for c, q in zip(row, delta, strict=True))
        for k, row in zip(key, state, strict=True)
    )


def feedback(state, inverse):
    """A bounded gate can simulate the negative gate with an extra state read."""
    key, beta, value = inverse
    old = mv(transpose(state), key)
    corrected = tuple(r + 2 * beta * (v - r) for r, v in zip(old, value, strict=True))
    return Rule(key, F(1, 2), corrected)


def check(lower, key, triple, y):
    length, sigma, d = triple
    x = observation(lower, key, length)
    state = encode(lower)
    update = rule(state, x, y, sigma)
    if update.key != key or update.beta != 1 - F(sigma, d):
        raise ArithmeticError("incorrect synthetic direction")
    new = apply(state, update)
    old_moments = decode(state)
    direct = gaussian(*old_moments, x, y, sigma)
    if decode(new) != direct:
        raise ArithmeticError("Gaussian update")
    inverse = rule(new, x, y, sigma, remove=True)
    if inverse != Rule(key, 1 - F(d, sigma), update.value):
        raise ArithmeticError("invalid inverse parameters")
    recovered = apply(new, inverse)
    if recovered != state or gaussian(*direct, x, y, sigma, remove=True) != old_moments:
        raise ArithmeticError("inverse")
    if apply(recovered, rule(recovered, x, y, sigma)) != new:
        raise ArithmeticError("reapplication")
    if apply(new, inverse._replace(beta=max(F(0), inverse.beta))) == state:
        raise ArithmeticError("clipped inverse unexpectedly succeeded")
    if apply(new, feedback(new, inverse)) != state:
        raise ArithmeticError("extra-read control")


def small(n):
    """A rational approach to zero with y = sigma = 1 and ||z|| > 0."""
    if n < 2:
        raise ValueError("n must exceed 1")
    length = F(2 * n, n**2 - 1)
    state = encode(FACTORS["identity"])
    x = (length, 0, 0)
    u = rule(state, x, 1, 1)
    if u.value[-1] != n or u.beta != F(2, n**2 + 1):
        raise ArithmeticError("small input scale")
    if decode(apply(state, u)) != gaussian(*decode(state), x, 1, 1):
        raise ArithmeticError("small update")
    return {
        "length": str(length),
        "value": n,
        "beta": str(u.beta),
        "beta_times_value": str(u.beta * u.value[-1]),
    }


PROOF = {
    "forward": "Write a=||L^T x||>0, c=sigma/d, A=I-(1-c)kk^T. Then Ak=ck, A^2=I-(a/d)^2 kk^T and Lk=Px/a. The new factor is L A. The covariance becomes P-(Px)(Px)^T/d^2.",
    "mean": "The last column becomes A theta + (1-c) k v4. Since c(1-c)v4=a y/d^2, the mean is L A^2 theta + (a y/d^2)Lk = mu + Px(y-x^T mu)/d^2. This is the posterior for a Gaussian prior and independent additive N(0,sigma^2) scalar noise.",
    "inverse": "Immediately after the update Lnew^T x=c a k. Set h=sqrt(sigma^2-||Lnew^T x||^2)=sigma c. The inverse uses the same key and same value because (h+sigma)/(sigma c a)=(d+sigma)/(sigma a). Its gate 1-sigma/h=1-1/c inverts the affine map along k and fixes every orthogonal component.",
    "bounded": "With zero first three values and unit keys, gates in [0,1] are contractions on the factor columns. The forward step strictly reduces their total squared norm for L^T x nonzero, so even several such gates cannot restore it. This restriction does not cover state-dependent nonzero values: with an extra read r=k^T S use gate 1/2 and value r+2 beta_inverse (v-r).",
    "zero_and_limit": "If L^T x=0 then Px=0. Skip the entire step without forming k or v. For sigma=y=1, a=2n/(n^2-1) tends to zero, v4=n diverges, but beta v4=2n/(n^2+1) tends to zero. Rational arithmetic does not test finite precision.",
    "direct_form": "Since beta=a^2/(d(d+sigma)) and beta v4=a y/(sigma d), the increment is -z(z^T S)/(d(d+sigma)) plus z y/(sigma d) in the last column. Direct arithmetic can omit the normalized key and the large value.",
    "scope": "Exact moments for a known scalar observation model. Removing the immediately preceding observation restores the same factor. No claim about exact factor restoration out of order, backbone learning, runtime or peak memory.",
}


def audit():
    keys = directions()
    if len(set(keys)) != 24 or any(dot(k, k) != 1 for k in keys):
        raise ArithmeticError("directions")
    counts = {}
    for name, lower in FACTORS.items():
        counts[name] = 0
        for key, triple, y in product(keys, TRIPLES, TARGETS):
            check(lower, key, triple, y)
            counts[name] += 1
        state = encode(lower)
        for y in TARGETS:
            x = (0, 0, 0)
            if rule(state, x, y, 1) is not None or gaussian(
                *decode(state), x, y, 1
            ) != decode(state):
                raise ArithmeticError("zero observation")
    n = sum(counts.values())
    return {
        "directions": len(keys),
        "theta": THETA,
        "factors": {
            name: [list(map(str, row)) for row in lower]
            for name, lower in FACTORS.items()
        },
        "length_sigma_d": TRIPLES,
        "observations": TARGETS,
        "cases_by_factor": counts,
        "forward_exact": n,
        "inverse_and_reapply_exact": n,
        "clipped_inverse_failed": n,
        "extra_read_inverse_exact": n,
        "zero_noops": len(FACTORS) * len(TARGETS),
        "small": [small(i) for i in (4, 64, 1024, 65536)],
        "proof": PROOF,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
