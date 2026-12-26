"""R7116. Independent replay of the one-call verification policies."""

import numpy as np
import rtm_repair_reliant_audit as prior
import rtm_repair_tagbank_tools as tools

_STATES = ((1, 1), (-1, -1), (-1, 1), (1, -1), (0, 1), (1, 0))
_VARIANT = np.array([0, 1, 0, 1])


def _conflicts(gram, labels):
    """Leave out each support input with both its outcomes. Keep negative votes."""
    result = np.zeros((4, 16), np.int8)
    for slot, world in np.ndindex(16, 4):
        marks = labels[slot] * np.array(_STATES[world])[_VARIANT]
        for v in (0, 1):
            held = _VARIANT == v
            probes = gram[slot].transpose(1, 0, 2)[held]
            score = prior._compare(gram[slot], probes, np.where(held, 0, marks))
            result[world, slot] += np.sum(prior._vote(score) * marks[held, None])
    return result


def _correction(positive, checked, original, correlation):
    """Return three repaired state IDs for one observed past reply."""
    r = 1 if positive else -1
    signs = list(original)
    signs[checked] *= r
    result = []
    for multiplier in (1, 0, r * int(np.sign(correlation))):
        edited = signs.copy()
        edited[1 - checked] *= multiplier
        result.append(_STATES.index(tuple(edited)))
    return result


def _plan(data, slot, labels, conflict, trust):
    examples = np.asarray(data["example"])
    history = np.asarray(data["historyExample"])
    if examples.shape != (128, 2) or history.shape != (64, 2):
        raise ValueError("Missing visible pairs")
    history = history.reshape(16, 4, 2)
    state = np.empty((4, 2, 6, 16), np.int8)
    live = np.zeros((4, 2, 6, 128), bool)
    action = np.zeros((4, 128), np.int8)
    for k in range(16):
        tickets = np.flatnonzero(slot == k)
        if len(tickets) != 8:
            raise ValueError("Expected eight live requests per slot")
        g = k // 2
        archive = history[k]
        if (archive[:2, 0] != archive[2:, 0]).any() or (
            archive[:2, 1] == archive[2:, 1]
        ).any():
            raise ValueError("Need two different replies to each historical input")
        # These are alternative one-call branches. A history branch uses
        # just the response for its selected input, never the opposite reply.
        observed = [tools.execute(g, 0, x) for x in archive[:2, 0]]
        for world, original in enumerate(_STATES[:4]):
            chosen = tickets[np.argmin(abs(trust[world, tickets]))]
            x, y = examples[chosen]
            action[world, chosen] = 1 if tools.execute(g, 0, x) == y else -1
            c = conflict[world, k]
            live[world, :, 1, chosen] = True
            live[world, :, 5, chosen] = c > 0
            marks = labels[k] * np.array(original)[_VARIANT]
            for v in (0, 1):
                row = np.flatnonzero((_VARIANT == v) & (marks > 0)).item()
                matched = observed[v] == archive[row, 1]
                corrected, suspended, propagated = _correction(matched, v, original, c)
                state[world, v, :, k] = (
                    world,
                    world,
                    corrected,
                    suspended,
                    propagated,
                    world if c > 0 else propagated,
                )
    return state, live, action


def rebuild(data, fixed):
    """Return signed agreement, post-call state, live mask and endpoint votes."""
    slot, labels = prior._routes(data)
    gram = prior._read(data, "gram", (16, 4, 4, 4))
    readers = prior._read(fixed, "readers", (6, 12, 128))
    writes = prior._read(fixed, "damaged", (2, 6, 5, 128))[:, :, :1]
    if not np.isin(writes, (-1, 0, 1)).all():
        raise ValueError("Expected ternary write decisions")
    conflict = _conflicts(gram, labels)
    state, live, action = _plan(data, slot, labels, conflict, readers[:4, -1])
    direct = np.broadcast_to(prior._vote(readers), (2, 6, 12, 128))
    # Gather by final state and ticket before moving the model axis to front.
    bank = np.concatenate((writes.astype(np.int8), direct), axis=2).transpose(
        1, 3, 0, 2
    )
    selected = bank[state[..., slot], np.arange(128)].transpose(4, 0, 1, 2, 5, 3)
    decision = np.where(
        live[None, ..., None, :], action[None, :, None, None, None, :], selected
    )
    return conflict, state, live, decision
