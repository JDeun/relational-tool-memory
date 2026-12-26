"""R5939. Hold fixed the scorer before inspection and price the same single response."""

import numpy as np
import rtm_exemplar_score as original
import rtm_exemplar_value as plan

p = plan.p
DEST = p.source.file(5939, "inspection-score")


def loss(forecast, reply, truth):
    order = np.where(reply, 0, 1)
    target = truth[:, plan.fit.OTHER]

    def using(f):
        return np.where(f[..., None] == 0, forecast[..., 0, :], forecast[..., 1, :])

    q = np.array(plan.fit.Q)[:, None, None, None]
    right = (using(order) - target) ** 2
    wrong = (using(1 - order) - target) ** 2
    return ((1 - q) * right + q * wrong).mean(-1)


def compare(diff):
    delta = diff.mean(-1)
    se = diff.std(-1, ddof=1) / np.sqrt(24)
    return delta, se, (delta >= 0.005) & (delta > 2 * se)


def score(v, reply, truth):
    if (
        reply.shape != (24, 4)
        or reply.dtype != bool
        or truth.dtype != bool
        or not np.array_equal(reply, truth)
    ):
        raise ValueError("Changed observations")
    prior = loss(v["prior"], reply, truth)
    paid = loss(v["posterior"], reply, truth) + plan.PRICE / 3
    arm = loss(v["after"], reply, truth) + plan.PRICE / 3
    tool = np.where(v["mask"], paid[:, :, None], prior[:, :, None]).mean(-1)
    incremental = np.where(
        v["mask"][:, :1, 1:], arm[:, :, None], prior[:, :1, None]
    ).mean(-1)
    np.testing.assert_allclose(tool[:, 0, 1:], incremental[:, 4], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(tool[:, :, 0, 2], tool[:, :, 2, 2])
    d, se, passes = compare(tool[:, :, :2] - tool[:, :, 2:3])
    g, sd, qual = compare(incremental - incremental[:, :1])
    return {
        "tool": tool,
        "cost": tool.mean(-1),
        "selected": v["mask"][:, :, 2].sum(axis=(-2, -1)),
        "delta": d,
        "se": se,
        "passes": passes,
        "policyCandidate": passes.all((0, 2)),
        "armTool": incremental,
        "armCost": incremental.mean(-1),
        "gain": g,
        "armSE": sd,
        "armPass": qual,
        "candidate": np.asarray(qual[:, 1:, :, :2].all()),
    }


def report():
    v = p.io.load(plan.DEST, p.PINS[5938])
    for k, x in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], x)
    a = p.io.load(original.obs.DEST, p.PINS[5935])
    r = p.io.load(original.DEST, p.PINS[5936])
    out = score(v, a["reply"], r["truth"])
    np.testing.assert_allclose(
        out["tool"][:, 0, 0], r["tool"][:, -1], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        out["tool"][:, :, 1, :2], r["tool"][:, [4, 7], :2], atol=1e-12, rtol=0
    )
    return {
        "run": 5939,
        "registration": plan.REG,
        "sources": [p.PINS[n] for n in (5935, 5936, 5938)],
        "axes": "cost=model,basis,rule,noise. selected=model,basis,noise per 96 scenarios. armCost=model,arm,always or selected,noise. delta=other rule minus selected. gain=control minus joint.",
    }, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p.io.save(DEST, *report())
