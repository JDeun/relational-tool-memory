"""R6556. Paired tests for information, representation and write location."""

import numpy as np
import rtm_repair_drift_ablate as ablate
import rtm_repair_drift_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6556, "compare")
FREEZE = "ea7450fd2a4b6b3f67b8bc6a6f7a041445bb4b51"
RULES = ("both", *ablate.channels.RULES)


def comparisons(rate):
    primary = rate[:, :, :, 0]
    diff = primary[:, :, 0, None] - primary[:, :, 1:]
    tests = diff[:, :, :, 2] >= 0.001 - 1e-12
    simpler = (
        -diff[:, :, 2] >= np.array([-0.001, -0.001, 0.001, -0.001])[:, None] - 1e-12
    )
    refs = np.stack(
        [
            rate[:, :, :, 1],
            rate[:, :, :, policy.EXT].max(3),
            rate[:, :, :, policy.MATCH].max(3),
        ],
        -1,
    )
    margin = primary[..., None] - refs
    gate = margin >= np.array([0.03, 0.01, 0.01]) - 1e-12
    return {
        "diff": diff,
        "tests": tests,
        "simpler": simpler,
        "margin": margin,
        "gate": gate,
        "accept": np.array(
            [
                tests[:, :, :2].all(),
                tests[:, :, 2].all(),
                simpler.all(),
                gate[:, :, 0, 2].all(),
                gate[:, :, 3, 2].all(),
            ]
        ),
    }


def report():
    y = io.load(score.DEST, PINS[6540])
    u = io.load(ablate.DEST, PINS[6555])
    full = io.load(score.data.file(6550, "effect"), PINS[6550])
    alt = (
        0.61375
        + 0.21375
        * np.einsum("...gpt,gpt->...gp", u["choice"], y["edge"])
        / score.stream.LENGTH
    )
    path = np.concatenate([full["path"][:, :, None], alt], axis=2)
    rate = path.mean(-1)
    np.testing.assert_array_equal(
        rate[:, :, 0, score.ROUTE], rate[:, :, 3, score.ROUTE]
    )
    return {
        "run": 6556,
        "registration": ablate.channels.REG,
        "freeze": FREEZE,
        "sources": [PINS[i] for i in (6540, 6550, 6555)],
        "rules": RULES,
        "heads": policy.HEADS,
        "layout": "R6540 path and rate with four channel interventions. Diff of both against alternatives. Accept strong combination over each single, strong over sum, simplification all conditions, strong unique for both and for sum respectively.",
    }, {"path": path, "rate": rate, **comparisons(rate)}


if __name__ == "__main__":
    io.save(DEST, *report())
