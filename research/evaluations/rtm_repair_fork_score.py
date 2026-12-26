"""R6139. Validate actual held calls, ambiguity and evidence correction."""

import numpy as np
import rtm_repair_fork_actions as actions

plan = actions.plan
data = plan.data
PINS = data.PINS
io = data.io
DEST = data.data.file(6139, "fork-score")


def report():
    a = io.load(data.DEST, PINS[6136])
    v = io.load(plan.DEST, PINS[6137])
    b = io.load(actions.DEST, PINS[6138])
    pairs = data.data.identical.pairs()
    target = []
    for k, r, _ in data.CONDITIONS:
        trials = np.array(
            [
                [data.call(pairs[k], r, x, 2, j) == "" for j in (0, 1)]
                for x in a["query"]
            ]
        )
        if not (trials.sum(1) == 1).all():
            raise ValueError("Invalid intervention")
        target.append(trials[:, 0])
    target = np.asarray(target)
    kept = b["keep"]
    single = kept.sum(-1) == 1
    perfect = (plan.predictions(a["query"])[None] == target[:, None]).all(-1)
    identified = single & (perfect[:, None] & kept).any(-1)
    p = b["prob"]
    first = (p >= 0.5) == target[:, None]
    valid = b["held"][:, None]
    exact = b["repair"] == ""
    np.testing.assert_array_equal(
        first[np.broadcast_to(valid, first.shape)].reshape(exact.shape), exact
    )
    loss = ((p - target[:, None]) ** 2 * valid).sum(-1) / 7
    clean = a["auditReceipt"] == ""
    restored = a["stored"].copy()
    for i, (_, _, pos) in enumerate(data.CONDITIONS):
        if pos >= 0:
            restored[i, pos] = clean[i, pos]
    corrected = plan.decide(a["old"], a["query"], restored)
    for key, value in corrected.items():
        np.testing.assert_array_equal(value, np.repeat(v[key][::9], 9, axis=0))
    np.testing.assert_array_equal(restored, clean)
    passed = (
        (v["keep"].sum(-1) == 2)
        & (kept[:, 0] == v["keep"]).all(-1)
        & identified[:, 1]
        & (loss[:, :2] == 0.25).all(-1)
        & (loss[:, 2] == 0)
        & exact[:, 2].all(-1)
    )
    return {
        "run": 6139,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6136, 6137, 6138)],
        "passed": bool(passed.all()),
        "layout": "No probe, revisit, distinguishing probe evaluated only on the seven common held settings. Fully crossed finite cases, not independent trials.",
    }, {
        "target": target,
        "identified": identified,
        "exact": exact,
        "loss": loss,
        "corrected": restored,
        "savedChanges": (clean != a["stored"]).sum(-1),
        "minimum": v["errors"].min(-1),
        "restoredMinimum": corrected["errors"].min(-1),
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
