"""TEFF. Separate device persistence from a shared source by changing one at a time."""

import json
from fractions import Fraction as F
from itertools import product

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
WORLDS = ((F(3, 4), F(1, 4)), (F(1, 4), F(3, 4)))
SIZES = (32, 128, 512)


def joint(a, b, rho, gamma):
    """Marginalize both hidden pairs and conditionally independent reports."""
    if abs(a) + abs(b) > 16 or max(abs(rho), abs(gamma)) > 1:
        raise ValueError("invalid channel or latent correlation")
    mass = [F(0)] * 4
    for (t, u), (s, v) in product(PAIRS, repeat=2):
        p = F(1 + t * u * rho, 4) * F(1 + s * v * gamma, 4)
        for i, (d, e) in enumerate(PAIRS):
            left = F(16 + d * (a * t + b * s), 32)
            right = F(16 + e * (a * u + b * v), 32)
            mass[i] += p * left * right
    c = sum(d * e * p for (d, e), p in zip(PAIRS, mass, strict=True))
    expected = F(a * a * rho + b * b * gamma, 256)
    if c != expected or mass != [F(1 + d * e * expected, 4) for d, e in PAIRS]:
        raise ArithmeticError("enumerated pair law and covariance disagree")
    return {"law": mass, "correlation": c, "match": mass[0] + mass[3]}


def risk(target, scale, moments, n):
    """First arm's mean product, optionally minus an independent control, divided by scale."""
    if n <= 0 or scale <= 0 or len(moments) not in (1, 2):
        raise ValueError("invalid risk inputs")
    mean = F(moments[0] - sum(moments[1:]), scale)
    bias = mean - target
    variance = F(sum(1 - c * c for c in moments), n * scale**2)
    return {
        "pairs": n * len(moments),
        "mean": mean,
        "bias": bias,
        "variance": variance,
        "mse": variance + bias**2,
    }


def case(a, b, rho, gamma):
    arms = {
        "passive": (rho, gamma),
        "fresh": (rho, 0),
        "swap": (0, gamma),
        "fresh_leak": (rho, F(1, 8)),
        "swap_leak": (-F(1, 8), gamma),
    }
    obs = {k: joint(a, b, *args) for k, args in arms.items()}
    c = {k: row["correlation"] for k, row in obs.items()}
    scale = F(a * a, 256)
    designs = {
        "passive": (c["passive"],),
        "fresh": (c["fresh"],),
        "fresh_leak": (c["fresh_leak"],),
        "difference": (c["passive"], c["swap"]),
        "difference_leak": (c["passive"], c["swap_leak"]),
    }
    return {
        "rho": rho,
        "gamma": gamma,
        "device_match": (1 + rho) / 2,
        "source_match": (1 + gamma) / 2,
        "observations": obs,
        "residual": c["passive"] - c["fresh"] - c["swap"],
        "residual_leak": c["passive"] - c["fresh_leak"] - c["swap_leak"],
        "rho_risk": {
            n: {k: risk(rho, scale, m, n) for k, m in designs.items()} for n in SIZES
        },
    }


def evaluate():
    channels = []
    for a, b in ((8, 8), (10, 6), (12, 4)):
        worlds = [case(a, b, *w) for w in WORLDS]
        one, two = (row["observations"] for row in worlds)
        channels.append(
            {
                "a": a,
                "b": b,
                "same_law": {k: one[k]["law"] == two[k]["law"] for k in one},
                "worlds": worlds,
            }
        )
    return {
        "experiment": "TEFF",
        "law_order": PAIRS,
        "pairs_per_arm": SIZES,
        "unclipped_rho": True,
        "channels": channels,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, default=str, separators=(",", ":")))
