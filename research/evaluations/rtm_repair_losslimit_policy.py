"""R6892. Symmetric optimal overrides with bounded independent-case expected loss."""

from math import comb

import numpy as np
import rtm_repair_trustshift_policy as src

REG = "4679d10fb75b56e1062698c59ae9842297baf6ff"
io, PINS = src.io, src.PINS
BUDGETS = (0.0, 0.005, 0.01, 0.02)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-losslimit-{label}.json"


DEST = file(6892, "policy")


def schedule(q, n):
    """Cost/gain of displacing the weak sign on opposition at count k."""
    a, b = 2 * q - 1
    if not 1 > a > b > 0 or not 0 <= n <= 20:
        raise ValueError("Need ordered informative probes and a registered count")
    k = np.arange(n + 1)
    multiplicity = np.array([comb(n, int(i)) for i in k])
    p = (1 + a * b) / 2
    plus = multiplicity * p**k * (1 - p) ** (n - k)
    minus = plus[::-1]
    gain = (a * abs(plus - minus) - b * (plus + minus)) / 8
    cost = multiplicity * 2.0 ** (-n) * b / 4
    relation = np.sign(2 * k - n)
    conflict = src.SIGNS.prod(-1)[None, :] * relation[:, None] < 0
    # Index by evidence count and the two observed signs. Both directions
    # of a given strength are grouped before partial budget allocation.
    return gain, cost, conflict


def allocate(gain, cost, cap):
    if (
        not cap >= 0
        or gain.shape != cost.shape
        or gain.ndim != 1
        or not np.all(cost > 0)
        or not np.array_equal(gain, gain[::-1])
        or not np.array_equal(cost, cost[::-1])
    ):
        raise ValueError("Expected finite symmetric gains and positive costs")
    if not np.isfinite(gain + cost).all() or not np.isfinite(cap):
        raise ValueError("Nonfinite rate or budget")
    ratio = gain / cost
    remaining = cap
    weights = np.zeros_like(ratio)
    dual = 0.0
    for rate in np.unique(ratio[ratio > 0])[::-1]:
        group = ratio == rate
        price = cost[group].sum()
        if remaining < price:
            weights[group] = remaining / price
            dual = rate
            break
        remaining -= price
        weights[group] = 1.0
    return weights, dual


def solve(q, n, cap):
    gain, cost, conflict = schedule(q, n)
    weights, dual = allocate(gain, cost, cap)
    conservative = (weights == 1).astype(float)
    x = np.stack([weights, conservative])
    actions = np.zeros((2, 21, 4))
    actions[:, : n + 1] = x[..., None] * conflict
    return actions, x @ gain, x @ cost, dual


def report():
    original = io.load(src.file(6890, "score"), PINS[6890])
    results = [solve(q, n, b) for q in src.QUALITY for n in range(21) for b in BUDGETS]
    out = {}
    for name, sequence in zip(
        ("flip", "gain", "loss", "dual"), zip(*results, strict=True), strict=True
    ):
        a = np.asarray(sequence)
        out[name] = a.reshape(2, 21, 4, *a.shape[1:])
    reference = original["accuracy"][:, 0, :, 4] - original["accuracy"][:, 0, :, 0]
    out["reference"] = reference
    out["halfRetained"] = out["gain"][:, -1, 2, 0] >= reference[:, -1] * 0.5 - 1e-12
    return {
        "run": 6892,
        "registration": REG,
        "sources": [PINS[6889], PINS[6890]],
        "limits": BUDGETS,
        "qualities": src.QUALITY.tolist(),
        "versions": ["fractional", "skipPartial"],
        "layout": "Quality, number of audits, independent loss limit, regime. Flip adds agreement count (zero-padded) and observed pair. Gain is relative to own probe under either coupled regime. Loss is relative to own probe under independence. Dual is the marginal price for the fractional optimum.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
