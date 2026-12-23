"""R8349. Reconstruct both delivered bits, audit choices and every second answer."""

import numpy as np
import rtm_repair_memotwinaudit_policy as p
import rtm_repair_memotwintext_policy as text
from rtm_repair_memotwinaudit_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8349, "verify")
eq = np.testing.assert_array_equal
_RULES = np.unpackbits(
    np.array([15, 240, 51, 204, 85, 170, 102, 153], np.uint8)[:, None],
    axis=1,
    bitorder="little",
)
_REPEAT_COLUMNS = (0, 0, 0, 0, 6, 7, 8, 9, 6, 6)


def _questions(tree):
    """Enumerate admissible original rules and split the surviving pairs."""
    states, support = tree["states"], tree["treesupport"]
    eq(np.sort(states), np.tile(np.arange(8), (128, 1)))
    eq(support.sum(axis=1), 4)
    first = np.empty(128, int)
    follow = np.empty((128, 2), int)
    resolved = np.empty((128, 2, 2), int)
    compatible = np.zeros((128, 2, 8), bool)
    for i in range(128):
        ids = np.flatnonzero(support[i])
        first[i] = np.flatnonzero(_RULES[ids].sum(axis=0) == 2)[0]
        for bit in (0, 1):
            pair = ids[_RULES[ids, first[i]] == bit]
            compatible[i, bit, pair] = True
            lo, hi = pair
            probe = np.flatnonzero(_RULES[lo] != _RULES[hi])[0]
            follow[i, bit] = probe
            resolved[i, bit, _RULES[pair, probe]] = pair
    eq(first, tree["treechoice"])
    eq(follow, tree["treefollow"])
    eq(compatible, tree["treeone"])
    eq(resolved, tree["treeresolved"])
    return first, follow, compatible, resolved


def _decisions(scores, compatible):
    """The audit wins iff the two extremal scores differ by more than ln(3)/8."""
    if scores.shape != (4, 8) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores for the first unqueried row")
    ids = np.flatnonzero(compatible.any(axis=0))
    leading = ids[scores[0, ids].argmax()]
    audit = np.zeros((2, 10), bool)
    for bit in (0, 1):
        agree = scores[:, compatible[bit]].min(axis=1)
        oppose = scores[:, compatible[1 - bit]].max(axis=1)
        repeat = 8 * (oppose - agree) > np.log(3.0)
        audit[bit, 0] = repeat[0]
        audit[bit, 2] = True
        audit[bit, 3] = not compatible[bit, leading]
        audit[bit, 4:8] = repeat
        audit[bit, 8] = True
    return audit


def _policy(tree, readers, first, compatible, resolved, j):
    """Construct potential outcomes before reading any actual responses."""
    audit = np.empty((128, 2, 10), bool)
    actions = np.empty((128, 2, 2, 8, 10), bool)
    for i, states in enumerate(tree["states"]):
        pos = np.flatnonzero(states != first[i])[0]
        audit[i] = _decisions(readers["scores"][j, i, pos, :4], compatible[i])
        for bit, answer in np.ndindex(2, 2):
            # An audit replaces the delivered bit. A new question instead
            # conditions the second query on that bit, even when it is wrong.
            repeated = readers["actions"][j, i, answer][:, _REPEAT_COLUMNS]
            fresh = np.empty((8, 10), bool)
            fresh[:, :4] = tree["two"][j, i, bit, answer, :, None]
            fresh[:, 4:] = _RULES[resolved[i, bit, answer], states, None]
            actions[i, bit, answer] = np.where(audit[i, bit], repeated, fresh)
    return audit, actions


def verify(tree, readers, truth, policy, z):
    first, follow, compatible, resolved = _questions(tree)
    branches = [
        _policy(tree, readers, first, compatible, resolved, j) for j in range(2)
    ]
    eq(np.stack([a for a, _ in branches]), policy["audit"])
    eq(np.stack([y for _, y in branches]), policy["actions"])

    # Convert the displayed target rows to canonical order for all lookups.
    target = truth["target"]
    canonical = np.take_along_axis(target, tree["states"].argsort(axis=1), axis=1)
    eq(canonical, _RULES[truth["rule"]])
    row = np.arange(128)
    repeat = canonical[row, first].astype(int)
    eq(repeat, truth["reply"])
    eq(repeat, z["repeat"])
    delivered = repeat[:, None] ^ np.arange(2)
    second_state = follow[row[:, None], delivered]
    new = np.take_along_axis(canonical, second_state, axis=1)
    eq(new, z["new"])
    eq(new[:, 0], truth["second"])
    results = []
    for j, (audit, actions) in enumerate(branches):
        success = np.empty((128, 2, 10), bool)
        audited = np.zeros((2, 10), np.int64)
        for i, error in np.ndindex(128, 2):
            bit = delivered[i, error]
            choose = audit[i, bit]
            audited[error] += choose
            predicted = np.where(
                choose, actions[i, bit, repeat[i]], actions[i, bit, new[i, error]]
            )
            success[i, error] = (predicted == target[i, :, None]).all(axis=0)
        eq(audited, z["audited"][j])
        eq(success, z["success"][j])
        archive = {k: v[j] for k, v in z.items() if k not in ("new", "repeat")}
        stats = check(success, truth["group"], archive)
        results.append({"success": success, "audited": audited, **stats})
    return {**p.h.stack(results), "new": new, "repeat": repeat}


def report():
    tree = io.load(p.h.DEST, PINS[8335])
    readers = io.load(text.DEST, PINS[8338])
    truth = io.load(p.h.p.file(8336, "score"), PINS[8336])
    policy = io.load(p.DEST, PINS[8347])
    z = io.load(p.file(8348, "score"), PINS[8348])
    return {
        "run": 8349,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8335, 8336, 8338, 8347, 8348)],
        "layout": "Independent log odds, both question branches and exact whole-table recovery for each delivery condition.",
    }, verify(tree, readers, truth, policy, z)


if __name__ == "__main__":
    io.save(DEST, *report())
