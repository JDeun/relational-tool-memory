"""R7147. Freeze follow-up decisions before using the second panel's target IDs."""

import numpy as np
import rtm_repair_followon_policy as future
import rtm_repair_freshgate_policy as first

io, PINS, REG = future.io, future.PINS, future.src.REG
POLICIES = (*first.POLICIES, "rollback", "deferredHard", "deferredSelective")
READERS = (*first.READERS, "residual", "late")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-deferkeep-{label}.json"


DEST = file(7147, "policy")


def commit(past):
    previous = past["state"]
    q = past["q"]
    if (
        previous.shape != (4, 2, 2, 11, 16)
        or q.shape != (4, 16)
        or not np.isin(previous, range(9)).all()
        or not ((q >= 0) & (q <= 1)).all()
    ):
        raise ValueError("Invalid first-period states or confidence")
    initial = previous[:, :, :, 0:1]
    if not (initial == np.arange(4)[:, None, None, None, None]).all():
        raise ValueError("Uninspected labels changed")
    # For a past inspection, use the two frozen alternatives that condition on
    # exactly that same reply. A live inspection authorizes no stored change.
    keep = q[:, None, None, None, :] <= 0.5 + 1e-12
    updated = np.where(keep, previous[:, :, :, 8:10], initial)
    return np.concatenate((previous, initial, updated), axis=3)


def choices(fixed, state, route):
    if route.shape != (128, 2) or state.shape != (4, 2, 2, 14, 16):
        raise ValueError("Expected follow-up slots and signed states")
    slot = route @ np.array([2, 1])
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced routes")
    bank = first.old.readers(fixed, True)
    dual = np.stack((fixed["residual"], fixed["late"]), axis=2)
    blank = np.repeat(fixed["choice"][:, None, 0:1, :], 2, axis=2)
    all_readers = np.concatenate((bank, np.concatenate((dual, blank), axis=1)), axis=2)
    result = np.empty((2, 4, 2, 2, 14, 25, 128), np.int8)
    for k in range(16):
        # No current reply, option order, or first-panel ticket is consulted here.
        tickets = np.flatnonzero(slot == k)
        selected = np.take(all_readers[..., tickets], state[..., k], axis=1)
        result[..., tickets] = selected
    if not np.array_equal(result[:, :, :, :, 0], result[:, :, :, :, 11]):
        raise ValueError("Rollback differs from no check on later requests")
    return result


def report():
    past = io.load(first.DEST, PINS[7138])
    check = io.load(first.file(7140, "verify"), PINS[7140])
    state = commit(past)
    next_data = io.load(future.src.DEST, PINS[7141])
    fixed = io.load(future.DEST, PINS[7144])
    slotcheck = check["past"] + check["live"]
    if (
        slotcheck[:, :, :, 0].any()
        or not (slotcheck[:, :, :, 1:] == 1).all()
        or not np.array_equal(
            check["past"][:, :, :, 10],
            np.broadcast_to(
                (past["q"] <= 0.5 + 1e-12)[:, None, None, :], (4, 2, 2, 16)
            ),
        )
    ):
        raise ValueError("Changed historical inspection budget or branch")
    decisions = choices(fixed, state, next_data["index"][:, :2].copy())
    return {
        "run": 7147,
        "registration": REG,
        "sources": [PINS[n] for n in (7138, 7140, 7141, 7144)],
        "methods": POLICIES,
        "readers": READERS,
        "layout": "Policy indices 0 to 10 retain previous states. 11 to 13 answer like 10 in period one then revert, commit hard or selectively commit only a past check. No inspection in period two. Axes model, world, first inspected variant, reply, policy, reader, new request.",
    }, {
        "state": state,
        "decision": decisions,
        "mix": past["mix"],
        "noise": past["noise"],
        "firstPolicy": np.array([*range(11), 10, 10, 10]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
