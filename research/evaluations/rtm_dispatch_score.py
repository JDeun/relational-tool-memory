"""R5959. Execute the frozen one-bit inspections and only the chosen repair."""

import numpy as np
import rtm_dispatch_codecs as codec
import rtm_dispatch_plan as plan
from rtm_prefix_locks import PINS

DEST = plan.data.file(5959, "dispatch-score")


def inspect(family, state, k):
    x = codec.record(family, 0)
    sender, receiver = divmod(state, 2)
    if k == 0:
        return 0
    if k == 1:
        return int(codec.encode(family, sender, x) == codec.encode(family, 0, x))
    if k not in (2, 3):
        raise ValueError("Unknown probe")
    wire = codec.encode(family, 0 if k == 2 else sender, x)
    try:
        return int(codec.decode(family, receiver, wire) == x)
    except ValueError:
        return 0


def convert(family, wire, action):
    if action == 0:
        return wire
    if action not in (1, 2):
        raise ValueError("Unknown converter")
    return codec.encode(family, 2 - action, codec.decode(family, action - 1, wire))


def execute(family, state, n, action):
    if not 1 <= n <= 31 or action not in range(4):
        raise ValueError("Expected a new record and one registered intervention")
    if action == 3:
        return 3, 0, ""
    sender, receiver = divmod(state, 2)
    original = codec.record(family, n)
    wire = codec.encode(family, sender, original)
    try:
        out = convert(family, wire, action)
    except ValueError as exc:
        return 1, 2, str(exc)
    calls = 2 + 2 * int(action != 0)
    try:
        result = codec.decode(family, receiver, out)
    except ValueError as exc:
        return 1, calls, str(exc)
    return (0 if result == original else 2), calls, repr(result)


def run(v):
    if codec.FAMILIES != plan.FAMILIES:
        raise ValueError("Codec order drift")
    d = v["decisions"]
    shape = (*d.shape[:-1], 4)
    bit = np.zeros(shape, int)
    action = np.zeros(shape, int)
    status = np.zeros((*shape, 31), int)
    calls = np.zeros_like(status)
    details = []
    for idx in np.ndindex(shape):
        _, f, _, _, state = idx
        k, no, yes = d[idx[:-1]]
        family = plan.FAMILIES[f]
        bit[idx] = inspect(family, state, k)
        action[idx] = yes if bit[idx] else no
        for j in range(31):
            y, c, receipt = execute(family, state, j + 1, action[idx])
            status[idx + (j,)] = y
            calls[idx + (j,)] = c
            details.append(receipt)
    # Construct the score only after execution. No counterfactual output
    # or source field is available to the inspection or action selector.
    fee = (d[..., 0] != 0) * v["fee"]
    risk = plan.COST[status].mean(-1) + fee[..., None]

    def weight(values):
        return np.einsum("mfhws,whs->mfw", values, v["counts"]) / 60

    fractions = np.stack([weight((status == j).mean(-1)) for j in range(4)], axis=-1)
    return {
        "bit": bit,
        "action": action,
        "status": status,
        "calls": calls,
        "receipts": np.asarray(details).reshape(status.shape),
        "inspections": (d[..., 0] != 0),
        "risk": risk,
        "loss": weight(risk) / 100,
        "fractions": fractions,
        "expectedCalls": weight(calls.mean(-1)) + 2 * (d[..., 0] != 0).mean(2),
    }


def report():
    v = plan.io.load(plan.DEST, PINS[5958])
    result = run(v)
    return {
        "run": 5959,
        "registration": plan.REG,
        "source": PINS[5958],
        "families": plan.FAMILIES,
        "policies": plan.POLICIES,
        "worlds": plan.WORLDS,
        "states": plan.STATES,
        "status": plan.STATUS,
        "axes": "bit and action=policy,family,history,world,state. status, receipts and calls append 31 targets. loss and expectedCalls=policy,family,world. fractions append status. Calls cover actual encode and decode invocations.",
    }, result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.io.save(DEST, *report())
