"""R6524. Assign equal inspection budgets for each action request before grading."""

import numpy as np
import rtm_repair_allocation_policy as alloc
import rtm_repair_equivariant_policy as core
import rtm_repair_recheck_policy as base

io = core.io
PINS = core.PINS
DEST = core.data.file(6524, "check")
RULES = alloc.RULES


def report():
    z = io.load(core.sample.DEST, PINS[6516])
    v = io.load(core.sample.source.previous.score.channel.DEST, PINS[6412])
    ids = z["eval"]
    for k, flip in enumerate(base.FLIPS):
        expected = ids.copy()
        expected[..., k] = v["reverse"][ids[..., k]]
        np.testing.assert_array_equal(ids[:, :, np.arange(4) ^ flip], expected)
    xy = v["part"][ids].sum(-1)
    q = io.load(core.DEST, PINS[6519])["prob"][:, core.routed.GATES.index("routeHalf")]
    out = np.stack([alloc.allocate(base.targets(m, xy, np.ones(48))[0]) for m in q])
    cost = out.sum(-1).mean((-1, -2))
    error = abs(cost - cost[:, :1])
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    return {
        "run": 6524,
        "registration": core.data.REG,
        "sources": [PINS[n] for n in (6412, 6516, 6519)],
        "rules": RULES,
        "layout": "Inspection by model, rule, ticket, group, independent history pair, observed sign pair, source. Expected cost is matched by ticket and group. All requests are actions.",
    }, {"inspect": out, "cost": cost, "error": error}


if __name__ == "__main__":
    io.save(DEST, *report())
