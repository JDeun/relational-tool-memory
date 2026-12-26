"""R7150. Choose a second diagnostic from the first reply alone."""

import numpy as np
import rtm_repair_deferkeep_policy as prev

io, PINS = prev.io, prev.PINS
REG = "e6d50d5bd2fc266e7ba3cde7809331d817fa54ed"
POLICIES = (
    "none",
    "one",
    "repeatIID",
    "repeatPersistent",
    "other",
    "twoRaw",
    "otherFlat",
    "adaptiveIID",
    "adaptive",
)
READERS = prev.READERS
SCENARIOS = ((0, 0), (0.5, 0), (1, 0), (0.5, 0.5), (1, 1))
H = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], np.int8)
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-reprobe-{label}.json"


DEST = file(7150, "policy")


def weights(q, v, r, other=None, s=None, correlation=0.0):
    prior = np.array([7 * q, q, 1 - q, 1 - q])
    same = H[:, v] == r
    mass = prior * np.where(same, 0.8, 0.2)
    if other is not None:
        match = H[:, v ^ int(other)] == s
        mass *= correlation * (same == match) + (1 - correlation) * np.where(
            match, 0.8, 0.2
        )
    return mass


def edit(mass):
    return np.where(mass @ (H == 1) >= (0.5 - EPS) * mass.sum(), 1, -1)


def risk(q, v, r, other, c):
    # Sum the two posterior Bayes losses with their conditional probabilities.
    expected = 0.0
    for s in (1, -1):
        mass = weights(q, v, r, other, s, c)
        expected += mass @ (H != edit(mass)).sum(-1)
    return expected / weights(q, v, r).sum()


def plan(q, v, r):
    repeat = risk(q, v, r, 0, 0)
    persistent = risk(q, v, r, 0, 0.5)
    other = risk(q, v, r, 1, 0)
    return np.array(
        [-1, -1, 0, 0, 1, 1, 1, other <= repeat + EPS, other <= persistent + EPS],
        np.int8,
    )


def update(policy, q, v, r, other, s):
    if policy == 0:
        return np.ones(2, int)
    if policy == 1:
        return edit(weights(q, v, r))
    if policy == 5:
        return np.roll([r, s], v)
    chance = 0.5 if policy in (3, 8) and other == 0 else 0.0
    return edit(weights(0.5 if policy == 6 else q, v, r, other, s, chance))


def matched_responses(first, past):
    # Look up actual outputs before deciding. Only the selected sign is
    # passed to each update. Every counterfactual uses the same two functions.
    reply = past["historyReply"]
    stored = first["historyExample"].reshape(16, 4, 2)
    if (
        reply.shape != (16, 2, 2)
        or not np.array_equal(stored[:, :2, 1], reply[:, :, 0])
        or not np.array_equal(stored[:, 2:, 1], reply[:, :, 1])
        or (reply[:, :, 0] == reply[:, :, 1]).any()
    ):
        raise ValueError("Expected distinct recorded responses per input")
    observed = np.empty((4, 2, 2, 16), np.int8)
    for w, v in np.ndindex(4, 2):
        positive = stored[:, v if H[w, v] > 0 else v + 2, 1]
        observed[w, v] = np.where(reply[:, v].T == positive, 1, -1)
    return observed


def histories(first, past):
    observed = matched_responses(first, past)
    second = np.empty((4, 2, 2, 9, 16), np.int8)
    state = np.empty((4, 2, 2, 2, 9, 16), np.int8)
    for w, v, b, k in np.ndindex(4, 2, 2, 16):
        q = past["q"][w, k]
        r = observed[w, v, b, k]
        inspections = plan(q, v, r)
        second[w, v, b, :, k] = inspections
        for i, other in enumerate(inspections):
            for c in (0, 1):
                s = None if other < 0 else observed[w, v ^ int(other), c, k]
                signed = H[w] * update(i, q, v, r, other, s)
                state[w, v, b, c, i, k] = np.flatnonzero((H == signed).all(1)).item()
    if not np.array_equal(
        state[:, :, :, 0, 1], past["state"][:, :, :, 8]
    ) or not np.array_equal(state[:, :, :, 0, :2], state[:, :, :, 1, :2]):
        raise ValueError("One-check control changed")
    return second, state


def choices(fixed, state, route):
    if route.shape != (128, 2) or state.shape != (4, 2, 2, 2, 9, 16):
        raise ValueError("Expected two inspections and paired routes")
    slot = route @ np.array([2, 1])
    bank = prev.first.old.readers(fixed, True)
    extra = np.stack([fixed["residual"][:, :4], fixed["late"][:, :4]], axis=2)
    predictions = np.concatenate((bank[:, :4], extra), axis=2)
    result = np.empty((2, 4, 2, 2, 2, 9, 25, 128), np.int8)
    for k in range(16):
        block = np.flatnonzero(slot == k)
        if len(block) != 8:
            raise ValueError("Unbalanced requests")
        result[..., block] = np.take(predictions[..., block], state[..., k], axis=1)
    return result


def report():
    past = io.load(prev.first.DEST, PINS[7138])
    first = io.load(prev.first.current.src.DEST, PINS[7132])
    second, state = histories(first, past)
    data = io.load(prev.future.src.DEST, PINS[7141])
    fixed = io.load(prev.future.DEST, PINS[7144])
    decision = choices(fixed, state, data["index"][:, :2].copy())
    return {
        "run": 7150,
        "registration": REG,
        "sources": [PINS[n] for n in (7132, 7138, 7141, 7144)],
        "methods": POLICIES,
        "readers": READERS,
        "scenarios": SCENARIOS,
        "layout": "Second inspection by world, first variant, first error, policy and history slot. -1 skip, 0 repeat, 1 use other. State adds a second error axis before policy. Decisions prepend model and replace slot with reader and follow-up request. No live inspection.",
    }, {"state": state, "second": second, "decision": decision, "mix": past["mix"]}


if __name__ == "__main__":
    io.save(DEST, *report())
