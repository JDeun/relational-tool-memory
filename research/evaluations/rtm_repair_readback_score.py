"""R6943. Measure absolute versus relative retention and composed decisions."""

import numpy as np
import rtm_repair_canaryjoint_policy as joint
import rtm_repair_canaryjoint_score as baseline
import rtm_repair_echo_data as echo
import rtm_repair_readback_policy as src

io, PINS = src.io, src.PINS
LOCK = "cdd6f1582e747b858eaf28aab59e1349b47d340142e36f5a630a6d2808663443"
COMMIT = "216020a8f914031c9989753b4f0c95352332ac81"
DEST = src.file(6943, "score")


def diagnose(decoded, side):
    if (
        decoded.shape != (2, 1024, 3)
        or not np.isfinite(decoded).all()
        or side.shape != (64,)
    ):
        raise ValueError("Incomplete bit panel")
    truth = src.targets(side)
    bit = 0.5 + 0.5 * (np.sign(decoded) * truth).mean(1)
    paired = []
    for j, flip in enumerate((3, 1)):
        positive = np.flatnonzero(truth[:, j] > 0)
        negative = positive ^ flip
        other = 1 - j
        if not np.array_equal(
            truth[negative, j], -truth[positive, j]
        ) or not np.array_equal(truth[negative, other], truth[positive, other]):
            raise ValueError("Pairing changed the wrong bit")
        change = decoded[:, positive, j] - decoded[:, negative, j]
        paired.append(0.5 + 0.5 * np.sign(change).mean(1))
    return bit, np.stack(paired, axis=1)


def grade(law, choice, side):
    if choice.shape != (2, 8, 2, 2, 2, 64, 2) or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Missing policies")
    # Use the original three-method grader with one discarded padding column.
    extended = np.concatenate([choice, choice[:, :1]], axis=1)
    return np.concatenate(
        [baseline.grade(law, part, side) for part in np.split(extended, 3, axis=1)],
        axis=1,
    )[:, :8]


def compare(rate, old, joint, pair):
    full = rate.mean((2, 3, 4, 6))
    mean = full.mean(-1)
    panel = np.concatenate(
        [
            full[:, [0, 1, 3, 4, 5, 6, 7]],
            old[:, :11].mean((2, 3, 4, 6)),
            joint[:, :2].mean((2, 3, 4, 6)),
        ],
        axis=1,
    )

    def diff(a):
        y = a.mean(-1)
        return y[:, 0] - y[:, 1:].max(1)

    gap = diff(panel)
    leave = np.stack([diff(panel[:, :, (pair != j).all(-1)]) for j in range(8)])
    return {
        "mean": mean,
        "gap": gap,
        "leave": leave,
        "explicitGain": mean[:, 3] - joint[:, 0].mean((1, 2, 3, 4, 5)),
        "candidate": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if LOCK != PINS[6942]:
        raise ValueError("Forecasts changed")
    law = io.load(echo.file(6926, "law"), PINS[6926])
    data = io.load(src.src.DEST, PINS[6933])
    old = io.load(src.src.file(6937, "score"), PINS[6937])
    parent = io.load(joint.file(6940, "score"), PINS[6940])
    policy = io.load(src.DEST, LOCK)
    side = old["side"]
    bit, paired = diagnose(policy["decoded"], side)
    rate = grade(law, policy["choice"], side)
    return {
        "run": 6943,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6933, 6937, 6940, 6942)],
        "methods": src.METHODS,
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Conditional hit as R6937. Bit: u,v,r. Paired: u,v, positive score greater than matched negative, ties half. Explicit gain versus R6940 both. Gap excludes deliberately reversed signals and the side oracle.",
    }, {
        "rate": rate,
        "bit": bit,
        "paired": paired,
        **compare(rate, old["rate"], parent["rate"], data["pair"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
