"""R6946. Grade recovery from a task-specific no-write reference."""

import numpy as np
import rtm_repair_canaryjoint_policy as joint
import rtm_repair_canaryjoint_score as grader
import rtm_repair_echo_data as echo
import rtm_repair_readref_policy as src

io, PINS = src.io, src.PINS
LOCK = "785c79648a061aa1ae296d42da9765e59b4592ebb19a3ef1df93f01f60521a9c"
COMMIT = "17ee289a2365b15d565037783b8c6462af2961a9"
DEST = src.file(6946, "score")


def measure(policy, side, law):
    if (
        policy["sign"].shape != (2, 9, 1024, 2)
        or not np.isin(policy["sign"], [-1, 0, 1]).all()
    ):
        raise ValueError("Missing decoded signs")
    labels = src.read.targets(side)[:, :2]
    bit = 0.5 + 0.5 * (policy["sign"] * labels).mean(2)
    rate = np.concatenate(
        [
            grader.grade(law, part, side)
            for part in np.split(policy["choice"], 3, axis=1)
        ],
        axis=1,
    )
    return bit, rate


def screen(rate, old, joint, prior, pair):
    methods = [
        rate[:, [0, 1, 3, 5, 6, 7, 8]],
        old[:, :11],
        joint[:, :2],
        prior[:, [0, 1, 3, 4, 5, 6, 7]],
    ]
    full = np.concatenate(methods, axis=1).mean((2, 3, 4, 6))

    def diff(x):
        y = x.mean(-1)
        return y[:, 0] - y[:, 1:].max(1)

    gap = diff(full)
    leave = np.stack([diff(full[:, :, (pair != j).all(-1)]) for j in range(8)])
    mean = rate.mean((2, 3, 4, 5, 6))
    return {
        "mean": mean,
        "gap": gap,
        "leave": leave,
        "gain": mean[:, 0] - prior[:, 0].mean((1, 2, 3, 4, 5)),
        "candidate": (gap >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if LOCK != PINS[6945]:
        raise ValueError("Wrong frozen policies")
    policy = io.load(src.DEST, LOCK)
    law = io.load(echo.file(6926, "law"), PINS[6926])
    data = io.load(src.data.DEST, PINS[6933])
    old = io.load(src.data.file(6937, "score"), PINS[6937])
    both = io.load(joint.file(6940, "score"), PINS[6940])
    prior = io.load(src.read.file(6943, "score"), PINS[6943])
    bit, rate = measure(policy, old["side"], law)
    return {
        "run": 6946,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6933, 6937, 6940, 6943, 6945)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "layout": "R6937 rates and R6943 bit convention for u and u*z. Gain uses R6943 single read, gap uses all eligible direct and internal controls.",
    }, {
        "bit": bit,
        "rate": rate,
        **screen(rate, old["rate"], both["rate"], prior["rate"], data["pair"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
