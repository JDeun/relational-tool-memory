"""R8181. Verify state inference, rush targets and paired comparisons."""

import numpy as np
import rtm_repair_memofollowuse_policy as p
from rtm_repair_memofollowuse_check import check
from rtm_repair_memofollowuse_replay import replay
from rtm_repair_memolinkexpand_verify import target

io, PINS = p.io, p.PINS
DEST = p.file(8181, "verify")


def actual(states, kind):
    a = states >= 2
    b = states % 2 == 1
    tests = (np.zeros_like(a), a, b, a == b)
    match = np.stack(tests, axis=-1)[np.arange(len(kind)), :, kind // 2]
    result = np.repeat(match[..., None], 2, axis=2)
    result[kind < 2, :, 1] = True
    return result ^ (kind % 2 == 1)[:, None, None]


def report():
    h = io.load(p.previous.DEST, PINS[8176])
    w = io.load(p.previous.file(8177, "score"), PINS[8177])
    d = io.load(p.source.DEST, PINS[8167])
    a = io.load(p.source.file(8170, "policy"), PINS[8170])["actions"]
    y = io.load(p.DEST, PINS[8179])
    z = io.load(p.file(8180, "score"), PINS[8180])
    eq = np.testing.assert_array_equal
    answers = replay(h, d["bits"][128:], a, w["nextState"], y)
    states = np.column_stack([target(w[k], w["code"]) for k in ("state", "nextState")])
    eq(states, z["states"])
    kind = d["kind"][128 + y["index"]]
    eq(kind, z["kind"])
    truth = actual(states, kind)
    eq(truth, z["truth"])
    return {
        "run": 8181,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8167, 8170, 8176, 8177, 8179, 8180)],
        "layout": "Rebuild state probabilities, every action, true predicates and paired resampled comparisons.",
    }, check(answers, truth, kind, z)


if __name__ == "__main__":
    io.save(DEST, *report())
