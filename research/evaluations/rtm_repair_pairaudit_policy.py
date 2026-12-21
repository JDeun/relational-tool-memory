"""R7078. Allocate two first-position checks per group of eight live requests."""

import numpy as np
import rtm_repair_axisprobe_data as prev
from rtm_repair_casewrite_tools import _run
from rtm_repair_exampleprobe_policy import operands

io, PINS = prev.io, prev.PINS
REG = "b73492991617a642e97307f744931c0768090422"
SIGNS = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], np.int8)
STRATEGIES = ("replayBoth", "diagnoseAndReplay", "diagnoseTwice", "twoLive", "none")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-pairaudit-{label}.json"


DEST = file(7078, "policy")


def observe(data):
    history = data["historyExample"].reshape(8, 2, 2, 2, 2)[:, 0]
    if not np.array_equal(history[:, 0, :, 0], history[:, 1, :, 0]):
        raise ValueError("Both roles must share the same historical input")
    probes = data["inputs"][:, 2:]
    parsed = operands(data["prompt"])
    if not (parsed != "").all():
        raise ValueError("No visible request pair")
    groups = data["index"][:, 0]

    def capture(inputs):
        return np.asarray(
            [_run(g, m, inputs[g, v]) for g, m, v in np.ndindex(8, 2, 2)]
        ).reshape(8, 2, 2)

    hist = capture(history[:, 0, :, 0])
    diag = capture(probes)
    live = np.asarray(
        [
            [_run(g, m, x) for g, x in zip(groups, parsed[:, 0], strict=True)]
            for m in range(2)
        ]
    )
    if (hist[:, 0] == hist[:, 1]).any() or (live[0] == live[1]).any():
        raise ValueError("Ambiguous returned value")
    recorded = np.stack(
        [history[:, (signs < 0).astype(int), np.arange(2), 1] for signs in SIGNS],
        axis=1,
    )
    observed = np.where(hist[:, None] == recorded[:, :, None], 1, -1)
    diagnosis = np.where(diag == data["outputs"][:, 0, 0, 2:][:, None], 1, -1)
    action = np.where(live == parsed[:, 1], 1, -1)
    return {
        "historyReply": hist,
        "diagnosticReply": diag,
        "liveReply": live,
        "parsed": parsed,
        "recorded": recorded,
        "observed": observed,
        "diagnosis": diagnosis,
        "liveChoice": action,
    }


def recover(old, rechecks):
    return [old, old * rechecks[0], old * rechecks[1]]


def mixed(mapping, recheck, variant):
    repair = [mapping, 1, 1]
    repair[1 + variant] = mapping * recheck
    return repair


def decisions(observed, diagnosis):
    # In each branch only the two outcomes allocated to that branch are visible.
    # Live probes replace a quarter of the unchanged row in expectation.
    plan = np.empty((8, 2, 4, 2, 2, 2, 5, 3), np.int8)
    for g, a, f, i, j, v in np.ndindex(*plan.shape[:-2]):
        old = 1 - 2 * a
        x, y = diagnosis[g, i, 0], diagnosis[g, j, 1]
        past = observed[g, f]
        plan[g, a, f, i, j, v] = [
            recover(old, (past[i, 0], past[j, 1])),
            mixed(x, past[j, v], v),
            [x if x == y else old, 1, 1],
            [old, 1, 1],
            [old, 1, 1],
        ]
    return plan


def report():
    data = io.load(prev.DEST, PINS[7072])
    out = observe(data)
    out["plan"] = decisions(out["observed"], out["diagnosis"])
    out["calls"] = np.array([2, 2, 2, 2, 0])
    return {
        "run": 7078,
        "registration": REG,
        "sources": [PINS[7072], PINS[7075]],
        "strategies": STRATEGIES,
        "layout": "Actual first endpoint responses under both possible orientations. Plan indexed by group, previous orientation estimate, English label corruption, first and second observed orientations, uniformly selected support and strategy. Last columns give action orientation and two label corrections. For twoLive use liveChoice on the two selected requests.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
