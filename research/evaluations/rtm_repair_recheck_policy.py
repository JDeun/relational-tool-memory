"""R6504. Choose whether and where to reread from observed magnitude and sign."""

import numpy as np
import rtm_repair_recheck_match as match
import rtm_repair_routing_policy as prior

p = match.p
io = p.io
PINS = p.PINS
DEST = match.file(6504, "policy")
RULES = (
    "impact",
    "matchedTime",
    "matchedBoth",
    "conflict",
    "agreement",
    "half",
    "always",
    "never",
)
FLIPS = (2, 1)


def targets(q, xy, active):
    if np.any(xy == 0) or abs(xy).max() > 1 + 1e-12 or not ((q >= 0) & (q <= 1)).all():
        raise ValueError("Expected two nonzero estimates and a probability")
    x, y = xy[..., 0], xy[..., 1]
    a = q[:, None, None, None] * abs(x)
    b = (1 - q[:, None, None, None]) * abs(y)
    peak = np.maximum(a, b).clip(0, 1)
    which = a >= b
    weights = active / max(float(active.sum()), 1.0)
    prob = np.einsum("t,tg->g", weights, peak.mean((-1, -2)))
    equal = np.broadcast_to(prob[None, :, None, None], peak.shape)
    conflict = np.broadcast_to(x * y > 0, peak.shape)
    ones = np.ones_like(peak)
    rate = np.stack(
        [peak, equal, equal, conflict, ~conflict, 0.5 * ones, ones, 0 * ones]
    )
    checks = np.stack([rate * which, rate * ~which], -1)
    checks[2] = rate[2, ..., None] * 0.5
    if (
        not np.isfinite(checks).all()
        or checks.min() < 0
        or checks.sum(-1).max() > 1 + 1e-12
    ):
        raise ArithmeticError("Invalid recheck probabilities")
    return checks, prob


def report():
    v = io.load(prior.sample.source.previous.score.channel.DEST, PINS[6412])
    z = io.load(prior.sample.DEST, PINS[6466])
    q = io.load(prior.DEST, PINS[6469])
    a = io.load(p.data.DEST, PINS[6494])
    g = io.load(p.DEST, PINS[6497])
    ids = z["eval"]
    for k, flip in enumerate(FLIPS):
        expected = ids.copy()
        expected[..., k] = v["reverse"][ids[..., k]]
        np.testing.assert_array_equal(ids[:, :, np.arange(4) ^ flip], expected)
    xy = v["part"][ids].sum(-1)
    focus = q["prob"][:, prior.GATES.index("routeHalf")]
    costs = []
    policy = []
    for m, values in enumerate(focus):
        # Count both requests without decoding the test intent.
        active = np.bincount(a["index"], weights=g["open"][m, 0, :96], minlength=48)
        inspection, cost = targets(values, xy, active)
        costs.append(cost)
        policy.append(inspection)
    return {
        "run": 6504,
        "registration": match.REG,
        "sources": [PINS[n] for n in (6412, 6466, 6469, 6494, 6497)],
        "rules": RULES,
        "layout": "Model, rule, ticket, population, history draw, observed sign variant, source. Cost matched over actively routed requests independent of their true purpose. Each inspection accesses at most one intact original record. No held grading key.",
    }, {"inspect": np.stack(policy), "match": np.stack(costs)}


if __name__ == "__main__":
    io.save(DEST, *report())
