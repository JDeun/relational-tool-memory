"""R5821. Fresh errors, counterbalanced prompts and calibration episodes."""

import numpy as np
import rtm_failure_log_fresh as fresh
import rtm_failure_log_prompt as old

io = old.io
REG = "2dda86f90202cdc7e46df4c9687b434aafdc4213"
DEST = io.ROOT / "rtm-autoresearch-5821-failure-log-calibration.json"
TEXT = io.ROOT / "rtm-autoresearch-5821-failure-log-text.json"


def order():
    return np.random.default_rng(582100).permutation(16)


def calibration():
    rng = np.random.default_rng(582101)
    pre, post = rng.choice([0.15, 0.5, 0.75, 0.95], size=(2, 4, 4096, 1))
    keep = rng.random(pre.shape) < 0.5
    return rng.random((4, 4096, 9)) < np.where((np.arange(9) < 4) | keep, pre, post)


def report():
    rows = fresh.collect()
    messages = fresh.validate(rows)
    if set(messages.flat) & set(io.load(old.prior.DEST, old.SOURCE)["messages"].flat):
        raise ValueError("Repeated diagnostic")
    shuffled = messages.ravel()[order()]
    prompts = np.array([[old.prompt(m, r) for r in (False, True)] for m in shuffled])
    return (
        {
            "run": 5821,
            "registration": REG,
            "tools": fresh.NAMES,
            "axes": "rows=tool,input,reverse,strict,field; messages=tool,strict; calibration=development tool,sequence,8 matches then label",
        },
        {"rows": rows, "messages": messages, "calibration": calibration()},
        {
            "run": 5821,
            "registration": REG,
            "axes": "messages=shuffled row; prompts=row,option order",
        },
        {"messages": shuffled, "prompts": prompts},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    a, b, c, d = report()
    io.save(DEST, a, b)
    io.save(TEXT, c, d)
