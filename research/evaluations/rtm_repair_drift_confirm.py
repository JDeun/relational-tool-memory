"""R6551. Independent trace filtering and paired comparison of the two updates."""

import json

import numpy as np
import rtm_repair_drift_effect as effect
import rtm_repair_drift_uncertainty as uncertainty
import rtm_repair_ordered_restore as restore
from test_repair_drift_belief import reference as independent
from test_repair_drift_reward import reference

score = effect.score
io = score.io
PINS = score.PINS
DEST = score.data.file(6551, "confirm")


def report():
    y = io.load(score.DEST, PINS[6540])
    old = io.load(effect.DEST, PINS[6550])
    z = io.load(score.stream.DEST, PINS[6535])
    a = io.load(score.data.DEST, PINS[6532])
    u = io.load(effect.alt.DEST, PINS[6549])
    trace = io.load(score.policy.trust.DEST, PINS[6536])
    estimates = io.load(effect.alt.belief.DEST, PINS[6546])
    check = independent(trace["selected"], trace["reply"])
    discrepancy = abs(check - estimates["prior"])
    np.testing.assert_allclose(discrepancy, 0, rtol=0, atol=1e-12)
    src = score.stream.mass
    mass = io.load(src.DEST, PINS[6441])
    tools = io.load(src.previous.score.prior.DEST, PINS[6402])
    choice = u["choice"][:, :, 0]
    expected = reference(
        choice,
        z["ticket"],
        y["topic"],
        a["family"],
        tools["point"],
        mass["cases"],
        z["clean"],
    )
    error = abs(expected - old["path"])
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    rows = []
    for m, name in enumerate(score.policy.trust.MODELS):
        p = score.data.file(6547 + m, "apply-" + name)
        v = io.load(p, PINS[6547 + m])
        audit = restore.audit(json.loads(p.read_text())["details"], v)
        rows.append({**audit, "lost": v["ordinary_lostCount"]})
    paired = np.stack([old["path"], y["path"][:, :, 0]], 2)
    center, interval, se = uncertainty.bootstrap(paired)
    np.testing.assert_allclose(
        center[:, 0], old["delta"][:, :, 0].mean((1, -1)), rtol=0, atol=1e-12
    )
    return {
        "run": 6551,
        "registration": effect.alt.belief.REG,
        "freeze": score.FREEZE,
        "sources": [
            PINS[i]
            for i in (6402, 6441, 6532, 6535, 6536, 6540, 6546, 6547, 6548, 6549, 6550)
        ],
        "layout": "Independent prediction and tool reward errors, R6455 control checks. R6544 paired resampling contrasts posterior with recent, posterior routeHalf, best posterior external and best posterior fixed. Averaged across populations and seeds, conditional on these prompts.",
    }, {
        "error": error,
        "priorError": discrepancy,
        "center": center,
        "interval": interval,
        "se": se,
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
