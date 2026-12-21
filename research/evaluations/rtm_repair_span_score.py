"""R6628. Replay each action selection with the same question-dependent mask."""

import numpy as np
import rtm_repair_replica_score as old
import rtm_repair_span_gate as gate
import rtm_repair_span_policy as policy

data = policy.data
io = data.io
PINS = data.PINS
DEST = data.file(6628, "score")
FREEZE = "4aef6afdd92c3b2c8deb7885b752366aa3482bbd"


def inputs():
    z = io.load(policy.replica.trust.DEST, PINS[6591])
    ticket = z["ticket"][list(policy.CONDITIONS)]
    active = io.load(gate.DEST, PINS[6622])["active"]
    v = io.load(policy.DEST, PINS[6627])["choice"]
    if (
        v.shape != (2, 2, 2, len(policy.HEADS), *ticket.shape)
        or (abs(v) > 1).any()
        or active.shape != (2, 8, 120)
    ):
        raise ValueError("Decision dimensions")
    return v, ticket, active


def routed(v, ticket, active, role):
    for m in range(len(v)):
        forced = v[m, :, role]
        off = forced[:, 1:2]
        for a in range(len(gate.HEADS)):
            mask = active[m, a, role * 48 + ticket]
            action = np.where(mask, forced, off)
            if a == 6:
                np.testing.assert_array_equal(action, forced)
            if a == 7:
                np.testing.assert_array_equal(
                    action, np.broadcast_to(off, action.shape)
                )
            yield m, a, action


def compare(rate):
    main = rate[:, :, :, 0]
    controls = np.stack(
        [
            rate[:, :, :, 1],
            *[rate[:, :, :, k].max(3) for k in (policy.EXT, policy.MATCH)],
        ],
        -1,
    )
    winners = np.stack(
        [rate[:, :, :, k].argmax(3) + k.start for k in (policy.EXT, policy.MATCH)], -1
    )
    gap = main[..., None] - controls
    passed = gap >= np.array([0.03, 0.01, 0.01]) - 1.0e-12
    return {
        "controls": controls,
        "winners": winners,
        "gap": gap,
        "passed": passed,
        "adopt": np.array(passed[:, :, 0, :2].all()),
    }


def report():
    v, ticket, active = inputs()
    coeff = io.load(old.DEST, PINS[6596])["edge"][list(policy.CONDITIONS)]
    path = np.empty((2, 2, 8, len(policy.HEADS), *ticket.shape[:-1]))
    for m, a, action in routed(v, ticket, active, 0):
        path[m, :, a] = old.measure(action, coeff)
    rate = path.mean(-1)
    return {
        "run": 6628,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[n] for n in (6591, 6596, 6622, 6627)],
        "heads": policy.HEADS,
        "gates": gate.HEADS,
        "scenarios": policy.SCENARIOS,
        "layout": "Expected joint reward by model, seed, activation, reader, condition, population, path. Compare to disabled, best direct and best fixed per cell. The first gate and first two conditions are primary.",
    }, {"path": path, "rate": rate, "change": rate - rate[:, :, 6:7], **compare(rate)}


if __name__ == "__main__":
    io.save(DEST, *report())
