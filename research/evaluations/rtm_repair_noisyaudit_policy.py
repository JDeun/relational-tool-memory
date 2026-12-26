"""R7123. Commit single-observation choices before computing any mixture score."""

import numpy as np
import rtm_repair_farbank_policy as prev
import rtm_repair_oneaudit_policy as old
from rtm_repair_farbank_tools import execute

io, PINS = prev.io, prev.PINS
REG = prev.src.REG
STATES = np.vstack((old.STATES, [[0, -1], [-1, 0], [0, 0]])).astype(np.int8)
POLICIES = (*old.POLICIES, "hard", "selective")
READERS = (*old.READERS, "off", *prev.METHODS[20:24])
NOISE = np.array([0, 10, 20, 30, 50], int)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-noisyaudit-{label}.json"


DEST = file(7123, "policy")


def posterior(c, v, r):
    """Integer mass makes inclusive keep, swap and abstain boundaries exact."""
    if v not in (0, 1) or r not in (-1, 1) or not -16 <= c <= 16:
        raise ValueError("Invalid evidence")
    signs = STATES[:4]
    same = signs[:, 0] * signs[:, 1] == np.sign(c)
    probability = 90 if abs(c) >= 4 else (65 if c else 50)
    likelihood = np.where(same, probability, 100 - probability)
    mass = np.array([70, 10, 10, 10]) * likelihood * np.where(signs[:, v] == r, 80, 20)
    keep = (mass[:, None] * (signs == 1)).sum(0)
    total = mass.sum()
    hard = np.where(2 * keep >= total, 1, -1)
    selective = np.where(4 * keep >= 3 * total, 1, np.where(4 * keep <= total, -1, 0))
    return np.stack([hard, selective]), keep / total


def replies(history, example, slot):
    by_input = history.reshape(16, 4, 2)
    stored = np.array(
        [execute(k // 2, b, by_input[k, v, 0]) for k, v, b in np.ndindex(16, 2, 2)]
    ).reshape(16, 2, 2)
    live = np.array(
        [
            [execute(k // 2, b, x) for b in (0, 1)]
            for k, (x, _) in zip(slot, example, strict=True)
        ]
    )
    if (stored[:, :, 0] == stored[:, :, 1]).any() or (live[:, 0] == live[:, 1]).any():
        raise ValueError("Nondiagnostic responses")
    return stored, live


def inspect_one(c, v, marked, reply):
    """All methods see the same single response for a historical probe."""
    edit = np.ones((8, 2), np.int8)
    for j in range(2, 6):
        policy = POLICIES[j]
        if old.plan(policy, c) == "past":
            edit[j] = old.correct(policy, c, v, marked, reply)
    edit[6:], prob = posterior(c, v, 1 if marked == reply else -1)
    return edit, prob


def actions(history, example, slot, labels, variant, c, strength, stored, live):
    if (
        slot.shape != (128,)
        or labels.shape != (4, 64)
        or strength.shape != (4, 128)
        or c.shape != (4, 16)
    ):
        raise ValueError("Invalid dimensions or visible routes")
    edits = np.ones((4, 2, 2, 8, 16, 2), np.int8)
    override = np.zeros((4, 2, 2, 8, 128), np.int8)
    prob = np.zeros((4, 2, 2, 16, 2))
    for w, k in np.ndindex(4, 16):
        block = np.arange(k * 4, k * 4 + 4)
        available = np.flatnonzero(slot == k)
        if len(available) != 8:
            raise ValueError("Incomplete live block")
        t = available[np.argmin(abs(strength[w, available]))]
        for v in range(2):
            pos = block[(variant[block] == v) & (labels[w, block] == 1)]
            if len(pos) != 1:
                raise ValueError("Missing positive historical reply")
            marked = history[pos[0], 1]
            for b in range(2):
                edits[w, v, b, :, k], prob[w, v, b, k] = inspect_one(
                    c[w, k], v, marked, stored[k, v, b]
                )
                # Live readers use the queried live reply, never the historical observation.
                answer = 1 if live[t, b] == example[t, 1] else -1
                override[w, v, b, 1, t] = answer
                if c[w, k] > 0:
                    override[w, v, b, 5, t] = answer
    return edits, override, prob


def bank(fixed):
    text = fixed["readers"]
    features = np.concatenate((text, -text[4:6]), axis=0)
    traces = np.concatenate([fixed["damaged"][:, :, 0], fixed["extra"]], axis=1)
    blank = fixed["values"][:, 0]
    direct = prev.frozen.vote(features)
    margins = (
        blank[:, None, None, :]
        + features[None, :, -1:, :] * np.array([0, 1, 4, 16, 64])[None, None, :, None]
    )
    choices = np.concatenate(
        [
            traces[:, :, None],
            np.broadcast_to(direct, (2, 8, 12, 128)),
            prev.frozen.vote(margins),
        ],
        axis=2,
    )
    off = np.broadcast_to(fixed["choice"][:, None, 0:1, :], (2, 1, 18, 128))
    return np.concatenate([choices, off], axis=1).astype(np.int8)


def lookup(edits, override, slot, choices):
    # The evaluation joins interventions to potential outcomes after choosing edits.
    final = STATES[:4, None, None, None, None, :] * edits
    match = (final[..., None, :] == STATES).all(-1)
    if not (match.sum(-1) == 1).all():
        raise ValueError("A policy produced an unobserved state")
    state = match.argmax(-1)
    selected = np.empty((2, 4, 2, 2, 8, 18, 128), np.int8)
    for i in range(9):
        np.copyto(
            selected,
            choices[:, i, None, None, None, None, :, :],
            where=(state[..., slot] == i)[None, ..., None, :],
        )
    signal = override[None, ..., None, :]
    return state, np.where(signal != 0, signal, selected)


def report():
    data = io.load(prev.src.DEST, PINS[7117])
    fixed = io.load(prev.DEST, PINS[7120])
    history = data["historyExample"]
    example = data["example"]
    slot = data["index"][:, :2] @ np.array([2, 1])
    v = data["historyIndex"][:, 3]
    labels = fixed["labels"][:4]
    c = np.stack(
        [
            old.consistency(history, data["historyIndex"][:, :2].copy(), v, row)
            for row in labels
        ]
    )
    past, live = replies(history, example, slot)
    edit, override, prob = actions(
        history, example, slot, labels, v, c, fixed["readers"][:4, -1], past, live
    )
    choices = bank(fixed)
    state, decision = lookup(edit, override, slot, choices)
    return {
        "run": 7123,
        "registration": REG,
        "sources": [PINS[n] for n in (7117, 7120)],
        "states": STATES.tolist(),
        "methods": POLICIES,
        "readers": READERS,
        "layout": "State axes: world, tested past input, response side (0 requested, 1 substituted), policy, slot. Decision adds leading backbone and replaces slot by reader and ticket. Each branch sees only its selected response. Prob tracks keep probabilities for each record given the selected historical observation. The policy always assumes 20 percent error. The mixture and noise arrays are scoring scenarios.",
    }, {
        "conflict": c,
        "action": edit,
        "prob": prob,
        "state": state,
        "live": override != 0,
        "override": override,
        "decision": decision,
        "historyReply": past,
        "liveReply": live,
        "mix": old.MIX,
        "noise": NOISE,
        "passed": fixed["passed"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
