"""R5921. Additional conditional ceiling, using labels only after scoring."""

import numpy as np
import rtm_amplitude_bound as oracle
import rtm_amplitude_score as score

plan = score.plan
io = score.io
pins = score.pins
DEST = plan.base.data.prior.file(5921, "amplitude-bound")


def report():
    x = io.load(plan.prev.data.DEST, pins[5903])
    v = io.load(plan.DEST, pins[5918])
    r = io.load(score.DEST, pins[5919])
    truth = r["truth"][0, 0]
    rows = []
    for i in range(2):
        lo, hi = plan.read(i, x)
        result = oracle.limits(
            lo["logits"],
            hi["logits"],
            plan.base.data.prior.old.orders()[1],
            truth,
            v["mask"][i, 0, 5, 0],
            v["scale"][i, 5],
        )
        np.testing.assert_allclose(
            result["tool"][0], r["tool"][i, 0, 5], atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(result["hits"][0], r["scoreHits"][i, 5])
        rows.append(result)
    return {
        "registration": plan.gate.REG,
        "run": 5921,
        "role": "post-registration diagnostic using known labels",
        "sources": [pins[i] for i in (5918, 5919)],
        "models": plan.p.MODELS,
        "arms": oracle.ARMS,
        "options": oracle.OPTIONS,
        "axes": "model,allowed set,then tool/item if applicable. choice adds display. The direct scale and direct checks are held fixed.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
