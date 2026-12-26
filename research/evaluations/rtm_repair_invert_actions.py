"""R6180. Intervention outcomes conditional on each reachable terminal action."""

import numpy as np
import rtm_repair_invert_policy as policy

PINS = policy.PINS
data = policy.data
io = policy.io
DEST = data.file(6180, "invert-actions")


def execute(pair):
    shape = (len(pair), 3, 2, 2)
    response = np.zeros(shape, np.int8)
    probe = np.full(shape, -1, np.int32)
    final = np.empty(shape, np.int32)
    words = {}
    for i, choice, fault, flip in np.ndindex(shape):
        idx = i, choice, fault, flip
        fix = bool(choice)
        if choice == 2:
            ok, msg = data.held.run(int(pair[i]), bool(fault), True)
            probe[idx] = words.setdefault(msg, len(words))
            fix = bool(ok) != bool(flip)
            response[idx] = 1 if fix else -1
        ok, msg = data.held.run(int(pair[i]), bool(fault), fix)
        if ok != bool(fix == bool(fault)):
            raise ValueError("Unexpected repair")
        final[idx] = words.setdefault(msg, len(words))
    return {
        "seen": response,
        "probe": probe,
        "final": final,
        "text": np.asarray(list(words)),
    }


def report():
    p = io.load(policy.DEST, PINS[6179])
    a = io.load(data.DEST, PINS[6170])
    out = {}
    for pre in policy.base.COHORTS:
        if set(np.unique(p[pre + "12"])) != {0, 1, 2}:
            raise ValueError("Expected three terminal actions")
        out.update({pre + "_" + k: v for k, v in execute(a[pre + "_pair"] - 3).items()})
    return {
        "run": 6180,
        "registration": policy.REG,
        "sources": [PINS[6170], PINS[6179]],
        "layout": "Shared conditional environment by case, terminal action, first-field fault, independent flip. Only terminal 2 executes an inspection. Every prefix uses terminal 2. Other actions receive no probe text or report. Charge per deployment of the conditional row.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
