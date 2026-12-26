"""R6550. Compare the two updates on the same inspection trace."""

import numpy as np
import rtm_repair_drift_alternative as alt
import rtm_repair_drift_score as score

PINS = score.PINS
io = score.io
policy = score.policy
DEST = score.data.file(6550, "effect")


def report():
    y = io.load(score.DEST, PINS[6540])
    acts = io.load(alt.DEST, PINS[6549])["choice"][:, :, 0]
    path = (
        0.61375
        + 0.21375
        * np.einsum("...gpt,gpt->...gp", acts, y["edge"])
        / score.stream.LENGTH
    )
    rate = path.mean(-1)
    delta = rate - y["rate"][:, :, 0]
    targets = np.array([-0.001, -0.001, 0.001, 0.001])
    tests = delta[:, :, 0] >= targets[:, None] - 1e-12
    baseline = np.stack(
        [rate[:, :, 1], rate[:, :, policy.EXT].max(2), rate[:, :, policy.MATCH].max(2)],
        -1,
    )
    margin = rate[:, :, 0, ..., None] - baseline
    gate = margin >= np.array([0.03, 0.01, 0.01]) - 1e-12
    starts = io.load(score.data.file(6541, "phase"), PINS[6541])["phase"]
    steps = 0.61375 + 0.21375 * acts[:, :, 0] * y["edge"]
    phase = steps.reshape(*steps.shape[:-1], 15, 48).mean((-3, -1))
    change = phase - starts[:, :, 0, 0]
    np.testing.assert_allclose(change.mean(-1), delta[:, :, 0], rtol=0, atol=1e-12)
    return {
        "run": 6550,
        "registration": alt.belief.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6540, 6541, 6549)],
        "layout": "Rates by model, seed, head, scenario, population. Delta relative to R6540 recent policy. Phase changes over 15 passes. Same three primary comparator gates as R6540.",
    }, {
        "path": path,
        "rate": rate,
        "delta": delta,
        "tests": tests,
        "phase": phase,
        "change": change,
        "baseline": baseline,
        "margin": margin,
        "gate": gate,
        "candidate": np.array(tests.all()),
        "adopt": np.array(gate[:, :, 2].all()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
