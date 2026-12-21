"""R7125. Replay one noisy reply and independently reconstruct the eight policies."""

import numpy as np
import rtm_repair_oneaudit_check as previous
from rtm_repair_reliant_audit import _read, _routes, _vote

_STATES = (*previous._STATES, (0, -1), (-1, 0), (0, 0))


def _posterior(c, v, reply):
    """Actions on the visible labels with exact integer posterior comparisons."""
    reliability = 18 if abs(c) >= 4 else (13 if c else 10)
    positive = [0, 0]
    total = 0
    for h, prior in zip(_STATES[:4], (7, 1, 1, 1), strict=True):
        # Omit the common denominator 10*20*5. At C=0 both products weigh ten.
        pair = reliability if h[0] * h[1] * c > 0 else 20 - reliability
        mass = prior * pair * (4 if h[v] == reply else 1)
        total += mass
        for i in (0, 1):
            if h[i] > 0:
                positive[i] += mass
    hard = tuple(1 if 2 * p >= total else -1 for p in positive)
    selective = tuple(
        1 if 4 * p >= 3 * total else (-1 if 4 * p <= total else 0) for p in positive
    )
    return hard, selective


def _policies(world, v, c, reply):
    hard, selective = _posterior(c, v, reply)

    def update(a, b):
        return (a, b) if v == 0 else (b, a)

    propagate = update(reply, int(np.sign(c)) * reply)
    changes = (
        (1, 1),
        (1, 1),
        update(reply, 1),
        update(reply, 0),
        propagate,
        (1, 1) if c > 0 else propagate,
        hard,
        selective,
    )
    left, right = _STATES[world]
    return [_STATES.index((left * x, right * y)) for x, y in changes]


def _plan(data, slot, labels, c, trust):
    from rtm_repair_farbank_tools import execute

    pairs = np.asarray(data["example"])
    archive = np.asarray(data["historyExample"])
    if pairs.shape != (128, 2) or archive.shape != (64, 2):
        raise ValueError("Incomplete visible pairs")
    state = np.empty((4, 2, 2, 8, 16), np.int8)
    live = np.zeros((4, 2, 2, 8, 128), bool)
    action = np.zeros((4, 2, 128), np.int8)
    for k, rows in enumerate(archive.reshape(16, 4, 2)):
        targets = np.flatnonzero(slot == k)
        if (
            len(targets) != 8
            or (rows[:2, 0] != rows[2:, 0]).any()
            or (rows[:2, 1] == rows[2:, 1]).any()
        ):
            raise ValueError(
                "Need eight requests and two distinct results per stored input"
            )
        g = k // 2
        for side in (0, 1):
            # Each row is a counterfactual check. Only the selected response
            # can enter its decision, even when the first function is misrouted.
            past = [execute(g, side, x) for x in rows[:2, 0]]
            for w, initial in enumerate(_STATES[:4]):
                ticket = targets[np.argmin(abs(trust[w, targets]))]
                x, y = pairs[ticket]
                action[w, side, ticket] = 1 if execute(g, side, x) == y else -1
                live[w, :, side, 1, ticket] = True
                live[w, :, side, 5, ticket] = c[w, k] > 0
                for v in (0, 1):
                    # The two stored outcomes for this variant are v and v+2.
                    first = v if labels[k, v] * initial[v] > 0 else v + 2
                    reply = 1 if past[v] == rows[first, 1] else -1
                    state[w, v, side, :, k] = _policies(w, v, int(c[w, k]), reply)
    return state, live, action


def _bank(fixed, readers):
    writes = _read(fixed, "damaged", (2, 6, 5, 128))[:, :, 0]
    extra = _read(fixed, "extra", (2, 2, 128))
    blank = np.asarray(fixed["choice"])[:, 0]
    margin = np.asarray(fixed["values"])[:, 0].astype(float)
    if (
        blank.shape != (2, 128)
        or margin.shape != blank.shape
        or not np.array_equal(blank, _vote(margin))
        or not np.isin(writes, (-1, 0, 1)).all()
        or not np.isin(extra, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid stored write or blank choices")
    bank = np.empty((2, 9, 18, 128), np.int8)
    bank[:, :6, 0] = writes
    bank[:, 6:8, 0] = extra
    direct = np.concatenate([readers, -readers[4:6]])
    bank[:, :8, 1:13] = _vote(direct)
    bank[:, :8, 13] = blank[:, None]
    for channel, gain in enumerate((1, 4, 16, 64), 14):
        bank[:, :8, channel] = _vote(margin[:, None] + gain * direct[None, :, -1])
    bank[:, 8] = blank[:, None]
    return bank


def rebuild(data, fixed):
    """Return conflict, final record state, live override mask and ternary votes."""
    slot, labels = _routes(data)
    gram = _read(data, "gram", (16, 4, 4, 4))
    readers = _read(fixed, "readers", (6, 12, 128))
    conflict = previous._conflicts(gram, labels)
    state, live, action = _plan(data, slot, labels, conflict, readers[:4, -1])
    bank = _bank(fixed, readers)
    # Do not let an observed live result affect another request in its slot.
    gathered = bank.transpose(1, 3, 0, 2)[state[..., slot], np.arange(128)]
    decision = np.where(
        live[None, ..., None, :],
        action[None, :, None, :, None, None, :],
        gathered.transpose(5, 0, 1, 2, 3, 6, 4),
    )
    return conflict, state, live, decision
