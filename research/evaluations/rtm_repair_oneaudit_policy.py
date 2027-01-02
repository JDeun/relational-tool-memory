"""R7114. Spend one diagnostic call on a historical or a live input, per slot."""

import numpy as np
import rtm_repair_reliant_policy as prev
from rtm_repair_tagbank_tools import execute

io, PINS = prev.io, prev.PINS
REG = "35c7a814edcbec798afdf5a7677eeb9193fd375a"
STATES = prev.src.STATES
POLICIES = (
    "none",
    "alwaysLive",
    "correctTested",
    "suspendOther",
    "alwaysPropagate",
    "adaptive",
)
READERS = ("both", *prev.METHODS[6:18])
MIX = np.array(
    [
        [70, 10, 10, 10],
        [100, 0, 0, 0],
        [80, 0, 10, 10],
        [50, 30, 10, 10],
        [0, 0, 50, 50],
    ],
    int,
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-oneaudit-{label}.json"


DEST = file(7114, "policy")


def consistency(history, hroute, variant, signs):
    """Signed agreement, with an entire input withheld in each direction."""
    if hroute.shape != (64, 2) or variant.shape != (64,) or signs.shape != (64,):
        raise ValueError("Need the two history inputs and signed receipts")
    votes = np.zeros((4, 64), int)
    for v in range(2):
        keep = np.where(variant == v, 0, signs)
        score = prev.direct.scores(
            history, np.repeat(history, 2, axis=0), np.repeat(hroute, 2, axis=0), keep
        )
        held = variant == v
        votes[:, held] = prev.vote(score[:4, ::2][:, held]) * signs[held]
    return votes.reshape(4, 16, 4).sum((0, 2))


def plan(policy, c):
    if policy == "none":
        return "skip"
    if policy == "alwaysLive" or (policy == "adaptive" and c > 0):
        return "live"
    if policy in POLICIES:
        return "past"
    raise ValueError("Unknown policy")


def correct(policy, c, checked, marked_output, reply):
    if plan(policy, c) != "past" or checked not in (0, 1):
        raise ValueError("Only one checked episode may authorize relabeling")
    r = 1 if reply == marked_output else -1
    edit = np.ones(2, dtype=np.int8)
    edit[checked] = r
    if policy == "suspendOther":
        edit[1 - checked] = 0
    if policy in ("adaptive", "alwaysPropagate"):
        edit[1 - checked] = np.sign(c) * r
    return edit


def route(history, example, slot, initial_labels, variant, conflict, strength):
    """Generate the deterministic reply table once. Pass just one reply to each branch."""
    if (
        slot.shape != (128,)
        or initial_labels.shape != (4, 64)
        or strength.shape != (4, 128)
    ):
        raise ValueError("Invalid visible input")
    where = np.array([np.flatnonzero(slot == k) for k in range(16)])
    if where.shape != (16, 8):
        raise ValueError("Expected eight live questions per slot")
    past = np.array(
        [[execute(k // 2, 0, history[4 * k + v, 0]) for v in (0, 1)] for k in range(16)]
    )
    live_reply = np.array(
        [execute(k // 2, 0, x) for k, (x, _) in zip(slot, example, strict=True)]
    )
    decisions = np.zeros((4, 2, 6, 128), np.int8)
    actions = np.ones((4, 2, 6, 16, 2), np.int8)
    for world, rep, method, k in np.ndindex(4, 2, 6, 16):
        policy = POLICIES[method]
        c = conflict[world, k]
        action = plan(policy, c)
        if action == "live":
            t = where[k, np.argmin(abs(strength[world, where[k]]))]
            decisions[world, rep, method, t] = (
                1 if live_reply[t] == example[t, 1] else -1
            )
        if action == "past":
            entries = np.arange(4 * k, 4 * k + 4)
            matches = entries[
                (variant[entries] == rep) & (initial_labels[world, entries] == 1)
            ]
            if len(matches) != 1:
                raise ValueError("Missing displayed positive")
            marked = history[matches[0], 1]
            actions[world, rep, method, k] = correct(
                policy, c, rep, marked, past[k, rep]
            )
    return actions, decisions, past, live_reply


def replay(actions, decisions, slot, internal, text):
    if (
        actions.shape != (4, 2, 6, 16, 2)
        or decisions.shape != (4, 2, 6, 128)
        or slot.shape != (128,)
    ):
        raise ValueError(
            "Expected a single action per world, audit variant, policy and slot"
        )
    # Translate visible edits to frozen potential outcomes only after all actions.
    final = STATES[:4, None, None, None, :] * actions
    which = (final[..., None, :] == STATES).all(-1)
    if not (which.sum(-1) == 1).all():
        raise ValueError("No matching frozen read")
    state = which.argmax(-1)
    readers = np.concatenate(
        [internal[:, :, None], np.broadcast_to(prev.vote(text), (2, 6, 12, 128))],
        axis=2,
    )
    chosen = np.empty((2, 4, 2, 6, 13, 128), np.int8)
    for s in range(6):
        np.copyto(
            chosen,
            readers[:, s, None, None, None, :, :].astype(np.int8),
            where=(state[..., slot] == s)[None, :, :, :, None, :],
        )
    override = decisions[None, :, :, :, None, :]
    return state, np.where(override != 0, override, chosen)


def report():
    data = io.load(prev.src.DEST, PINS[7108])
    fixed = io.load(prev.DEST, PINS[7111])
    h = data["historyExample"]
    v = data["historyIndex"][:, 3]
    labels = fixed["labels"][:4]
    c = np.stack(
        [consistency(h, data["historyIndex"][:, :2].copy(), v, y) for y in labels]
    )
    slot = data["index"][:, :2] @ np.array([2, 1])
    actions, decisions, hist, reply = route(
        h, data["example"], slot, labels, v, c, fixed["readers"][:4, -1]
    )
    state, choice = replay(
        actions, decisions, slot, fixed["damaged"][:, :, 0], fixed["readers"]
    )
    return {
        "run": 7114,
        "registration": REG,
        "sources": [PINS[n] for n in (7108, 7111)],
        "methods": POLICIES,
        "readers": READERS,
        "layout": "World, audit variant, policy, slot for final state. World order clean, both swapped, first swapped, second swapped. Choice also has leading model and trailing reader, ticket instead of slot. Deterministic first-function replies for 32 historical and 128 live inputs are cached. Each branch consults at most one reply per group-language slot. Only a queried live ticket gets a nonzero override. Mixtures in percent.",
    }, {
        "conflict": c,
        "action": actions,
        "state": state,
        "live": decisions != 0,
        "override": decisions,
        "decision": choice,
        "historyReply": hist,
        "liveReply": reply,
        "mix": MIX,
        "passed": fixed["passed"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
