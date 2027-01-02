"""R8322. Reconstruct every action from the two frozen response branches."""

import numpy as np
import rtm_repair_memotimeact_policy as p
from rtm_repair_memopair_replay import replay
from rtm_repair_memotimecross_check import check_action

io, PINS = p.io, p.PINS
DEST = p.file(8322, "verify")
eq = np.testing.assert_array_equal


def verify(x, raw, j, earlier, z, a, truth, score):
    ix = z["ix"]
    expected = replay(raw["sim"], raw["observed"])
    eq(expected["mask"], raw["partialmask"])
    eq(expected["choice"], raw["partialchoice"])
    np.testing.assert_allclose(
        expected["peaks"], raw["partialpeaks"], atol=1e-12, rtol=0
    )
    allow = x["access"][ix, 0] >= 0
    actions = np.empty((128, 2, 16), bool)
    target = np.empty(128, int)
    for i in range(128):
        pos = np.flatnonzero(truth["keep"][j, i])[2]
        eq(pos, a["position"][j, i])
        eq(x["testRow"][ix[i]], pos)
        target[i] = truth["target"][i, pos]
        state = int(raw["states"][i, pos])
        q, main, other = [(state >> k) & 1 for k in (2, 1, 0)]
        rules = [
            v for bit in (q, main, other, int(main == other)) for v in (1 - bit, bit)
        ]
        for order, mode in np.ndindex(2, 2):
            r = ix[i, order, mode]
            bare = x["base"][r, 1] > x["base"][r, 0]
            for bit in (0, 1):
                choice = x["scores"][r, bit].argmax()
                eq(choice, a["rule"][j, r, bit])
                decoded = np.full(16, bare)
                if allow[i, order, mode]:
                    logits = x["logits"][r, [bit, 3 + bit, 5 + bit]]
                    decoded[:3] = logits[:, 1] > logits[:, 0]
                    decoded[4:15] = earlier["actions"][j, i, bit, pos, 10:21]
                    decoded[15] = rules[choice]
                eq(decoded, a["actions"][j, r, bit])
                if mode and bit == truth["reply"][j, i]:
                    actions[i, order] = decoded
    return check_action(allow, actions, target, z["noun"], z["verb"], score)


def report():
    old = io.load(p.p.p.file(8275, "policy"), PINS[8275])
    truth = io.load(p.p.p.file(8276, "score"), PINS[8276])
    z = io.load(p.p.file(8318, "score"), PINS[8318])
    a = io.load(p.DEST, PINS[8320])
    score = io.load(p.file(8321, "score"), PINS[8321])
    rows = []
    for j in range(2):
        x, _, raw = p.h.inputs(j)
        rows.append(
            verify(x, raw, j, old, z, a, truth, {k: y[j] for k, y in score.items()})
        )
    return {
        "run": 8322,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (8273, 8274, 8275, 8276, 8315, 8316, 8318, 8320, 8321)
        ],
        "layout": "Check all replies, displayed states and independent comparisons for admission and action together.",
    }, p.h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
