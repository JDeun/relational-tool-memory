"""R7065. Replay parsed probes and enumerate old and fresh endpoint errors."""

import csv
from itertools import product

import numpy as np
import rtm_repair_exampleprobe_policy as src
from rtm_repair_anchorkey_verify import read
from rtm_repair_casetransfer_verify import tickets
from rtm_repair_casewrite_tools import _run, call

io, PINS = src.io, src.PINS
DEST = src.file(7065, "verify")
STALE = (0, 1, 6, 10, 20)
NOISE = (0, 1, 3, 5, 10)
DEN = 2 * 20 * 10 * 10 * 10


def counts():
    """Integer frequencies by conflict, true orientation and orientation used."""
    table = np.zeros((5, 5, 2, 2, 2), dtype=np.int64)
    for i, j in np.ndindex(5, 5):
        for true, change, left, right, noise in product((0, 1), repeat=5):
            old = true ^ change
            first, second = old ^ left, old ^ right
            buy = int(first != second)
            used = (true ^ noise) if buy else first
            weight = (
                (STALE[i] if change else 20 - STALE[i])
                * (1 if left else 9)
                * (1 if right else 9)
                * (NOISE[j] if noise else 10 - NOISE[j])
            )
            table[i, j, buy, true, used] += weight
    if (
        not (table.sum((2, 3, 4)) == DEN).all()
        or not (table[:, :, 1].sum((2, 3)) == 18 * DEN // 100).all()
    ):
        raise ValueError("Lost mass or changed probe budget")
    return table


def expected(actions, index):
    """Accumulate twice the number of hits so a tied decision gets one unit."""
    if actions.shape != (2, 2, 2, 9, 64) or not np.isin(actions, (-1, 0, 1)).all():
        raise ValueError("Invalid endpoint actions")
    actions = actions.astype(np.int64, copy=False)
    table = counts()
    hits = np.zeros((5, 5, 2, 2, 9, 64), np.int64)
    target = 1 - 2 * index[:, 2].astype(int)
    for buy, true, used in np.ndindex(2, 2, 2):
        # On agreement both methods apply the first old record without a call.
        sign = actions[:, used] if buy else actions[:1, used]
        twice = 1 + sign * target * (1 - 2 * true)
        mass = table[:, :, buy, true, used]
        hits += mass[:, :, None, None, None, None] * twice
    rate = hits / (2 * DEN)

    def difference(keep):
        means = rate[1, 0][..., keep].mean(-1)
        return (means[1] - means[0])[:, [0, 2]]

    main = rate[1, 0, 1].mean(-1)
    return {
        "rate": rate,
        "delta": difference(np.ones(64, dtype=bool)),
        "leave": np.stack([difference(index[:, 0] != g) for g in range(8)]),
        "uniqueDelta": main[:, 0] - main[:, 1:8].max(-1),
    }


def check_extraction(data, old, policy):
    """Replay the locked parser on both orders, independently of the IO oracle."""
    flags = policy["description"]
    if (
        flags.shape != (64,)
        or flags.dtype != np.bool_
        or policy["parsed"].shape != (64, 2)
    ):
        raise ValueError("Invalid description flags")
    for order in range(2):
        for t in range(64):
            visible = src.parse(data["prompt"][t, order])
            expected = ("", "") if visible is None else tuple(visible)
            if not np.array_equal(expected, policy["parsed"][t]):
                raise ValueError("Incorrect visible extraction")
            trigger = src.parse(old["prompt"][t, order])
            if flags[t] != bool(trigger is not None and all(trigger)):
                raise ValueError("Incorrect description trigger")


def replay(data, index, readers, policy):
    """A mistaken extraction must be executed as recorded, never silently repaired."""
    parsed, active = policy["parsed"], policy["active"]
    observed, failed = policy["observed"], policy["failed"]
    if (
        parsed.shape != (64, 2)
        or parsed.dtype.kind != "U"
        or active.shape != (64,)
        or active.dtype != np.bool_
        or not np.array_equal(parsed != "", np.repeat(active[:, None], 2, axis=1))
        or observed.shape != (2, 64)
        or observed.dtype.kind != "U"
        or failed.shape != (2, 64)
        or failed.dtype != np.bool_
    ):
        raise ValueError("Inconsistent extraction or response layout")
    choices = read(readers, "choice", (2, 2, 9, 64))[:, 0]
    if not np.isin(choices, (-1, 0, 1)).all():
        raise ValueError("Invalid clean reader")
    correct = np.all(parsed == data["example"], axis=1) & active
    actions = np.empty((2, 2, 2, 9, 64), dtype=np.int64)
    for mapping, t in np.ndindex(2, 64):
        group = index[t, 0]
        general = choices[..., t] * (1 - 2 * mapping)
        error = False
        if active[t]:
            x, desired = parsed[t]
            try:
                response = _run(group, mapping, x)
                selected = 1 if response == desired else -1
            except (ArithmeticError, ValueError, TypeError, csv.Error):
                response, selected, error = "", 0, True
        else:
            _, response = call(group, mapping, 0, 2)
            selected = general
        if observed[mapping, t] != response or failed[mapping, t] != error:
            raise ValueError("Incorrect first endpoint response")
        actions[0, mapping, :, :, t] = general
        actions[1, mapping, :, :, t] = selected
    if not np.array_equal(policy["action"], actions):
        raise ValueError("Incorrect probe decision or abstention")
    return actions, correct


def verify(data, old, readers, previous, policy, score):
    index = tickets(data, old)
    check_extraction(data, old, policy)
    actions, correct = replay(data, index, readers, policy)
    want = expected(actions, index)
    rate = want["rate"]
    before = read(previous, "rate", (5, 5, 5, 2, 9, 64))
    general_error = abs(rate[:, 0, 0] - before[:, 1, 0]).max(-1)
    # The analytic improvement applies only to uniquely determined, correctly
    # extracted examples. All tickets still contribute to the reported rates.
    role = (1 + actions[0, 0] * (1 - 2 * index[:, 2])) / 2
    predicted = np.stack([0.18 * (1 - e / 5) * (1 - role) for e in NOISE])
    gap = rate[:, :, 1] - rate[:, :, 0]
    identity = abs(gap - predicted[None])[..., correct].max(-1, initial=0)
    errors = {"generalError": general_error, "identityError": identity}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = diff.max(-1) if key == "rate" else diff
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect expected outcomes, group comparisons or identity")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "correct": correct,
        "active": np.asarray(policy["active"].sum()),
        "description": np.asarray(policy["description"].sum()),
        "failures": np.asarray(policy["failed"].sum()),
        "checked": np.asarray(rate.size),
        "decisions": np.asarray(actions.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.prev.DEST, PINS[7057])
    old = io.load(src.prev.prev.DEST, PINS[7051])
    readers = io.load(src.prev.file(7060, "policy"), PINS[7060])
    previous = io.load(src.prev.file(7061, "score"), PINS[7061])
    policy = io.load(src.DEST, PINS[7063])
    score = io.load(src.file(7064, "score"), PINS[7064])
    return {
        "run": 7065,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7051, 7057, 7060, 7061, 7063, 7064)],
        "layout": "Exact visible examples, single-endpoint responses and actions. Enumerate old-map changes, both recording errors and fresh errors with integer counts. Identity error covers only correctly extracted requests. All requests count toward rates.",
    }, verify(data, old, readers, previous, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
