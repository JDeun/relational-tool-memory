"""R6146. Separate corroboration, copied reports and sensitivity to pricing."""

import numpy as np
import rtm_repair_vote_transfer as transfer

score = transfer.score
plan = score.plan
PINS = plan.PINS
io = plan.io
DEST = plan.file(6146, "vote-detail")


def strata(layout, t, a):
    s = str(layout)
    trace = a["trace" + s]
    n = (trace >= 0).sum(-1)
    loss = (~a["success" + s]).mean(-1) + 0.04 * n
    w = t["weight" + s]

    def mean(x):
        return np.einsum("rjcm,rm->rjc", x, w)

    each = mean(loss).reshape(4, 5, 3, 12, 9).mean(3)
    counts = np.stack([mean(n == i).mean(-1) for i in range(4)], -1)
    ties = mean(a["prob" + s] == 0.5).mean(-1)
    return each, counts, ties


def report():
    t, a, z = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6142, score.actions.env), (6143, score.actions), (6144, score))
    ]
    by, dist, ties = [
        np.stack(q) for q in zip(*(strata(i, t, a) for i in range(2)), strict=True)
    ]
    np.testing.assert_allclose(
        by, np.broadcast_to(z["cost"][..., None, None], by.shape), atol=1e-12
    )
    np.testing.assert_allclose(dist.sum(-1), 1)
    np.testing.assert_allclose(dist @ np.arange(4), z["purchases"], atol=1e-12)
    source = z["sourceCost"]
    return {
        "run": 6146,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6142, 6143, 6144)],
        "arms": plan.ARMS,
        "layout": "Layout, calibrated rate, arm, then operation and historical error averaged over rules for strata, or 0..3 buys for counts. Tie probability uses purchased evidence only. Source fees count a copy once. Reprice the same decisions.",
    }, {
        "strata": by,
        "counts": dist,
        "ties": ties,
        "sourceCost": source,
        "sourceSaving": source.mean(1)[:, :4].min(-1) - source.mean(1)[:, 4],
        "copyFee": z["cost"] - source,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
