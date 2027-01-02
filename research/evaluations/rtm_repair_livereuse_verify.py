"""R7095. Verify two-reply feedback by exact counts relative to the current map."""

from itertools import product

import numpy as np
import rtm_repair_livereuse_policy as src
from rtm_repair_anchorkey_verify import read
from rtm_repair_pairaudit_verify import NOISE, WEIGHTS
from rtm_repair_streamcheck_verify import DIRECT, LENGTHS, positions

io, PINS = src.io, src.PINS
DEST = src.file(7095, "verify")


def rules():
    """Count opposing, agreeing and abstaining predictions."""
    table = np.empty((3, 3, 3), dtype=np.int64)
    for first, second in product((-1, 0, 1), repeat=2):
        votes = (first, second)
        opposed, aligned = votes.count(-1), votes.count(1)
        majority = -1 if opposed > aligned else 1
        table[first + 1, second + 1] = (
            -1 if opposed == 2 else 1,
            majority,
            0 if opposed == aligned else majority,
        )
    return table


def replay(index, stream, policy):
    rank = positions(index)
    by_group = np.lexsort((rank, index[:, 0])).reshape(8, 32)
    signed = (1 - 2 * index[:, 2].astype(int)) * np.array([[1], [-1]])
    if (
        not np.array_equal(stream["position"], rank)
        or not np.array_equal(stream["liveChoice"], signed)
        or not np.array_equal(policy["rows"], by_group)
        or not np.array_equal(policy["live"], signed[:, by_group[:, :2]])
        or not np.array_equal(policy["rule"], rules())
        or not np.array_equal(policy["calls"], [2, 2, 2])
    ):
        raise ValueError("Incorrect stream order, probe, rule or call count")
    return rank, by_group[:, :2]


def rates(choice, index, rank, first):
    """Condition on both call errors before averaging over label states.

    Multiplying by the true orientation cancels D. The old orientation is then
    correct with probability 43/50 at q=.05. The aligned vote times a fresh
    error sign equals the observable agreement, including a possible tie.
    """
    if choice.shape != (2, 4, 15, 256) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Invalid R7084 decisions")
    group, language, side = index[:, :3].astype(int).T
    truth = 1 - 2 * side
    choices = choice.astype(np.int64)
    table = rules()
    # Count twice the number of successes to give a tie exactly half credit.
    totals = np.zeros((2, 2, 2, 3, 2, 15, 256), dtype=np.int64)
    for english, korean in np.ndindex(4, 4):
        local = np.where(language == 0, choices[:, english], choices[:, korean])
        shared = WEIGHTS[english] * 6 if english == korean else 0
        independent = WEIGHTS[english] * WEIGHTS[korean]
        for old, weight in ((1, 43), (-1, 7)):
            aligned = local * (old * truth)
            initial = aligned[..., first]
            for i, j in np.ndindex(2, 2):
                x = initial[..., 0] * (1 - 2 * i)
                y = initial[..., 1] * (1 - 2 * j)
                action = table[x + 1, y + 1].transpose(3, 0, 1, 2)[..., group]
                # A tie on the third strategy uses this ticket's disabled
                # decision with the unchanged old orientation.
                hit = 1 + np.where(action == 0, aligned[:, 3:4], action * aligned)
                totals[0, i, j] += weight * shared * hit
                totals[1, i, j] += weight * independent * hit
    error = np.column_stack([10 - NOISE, NOISE])
    joint = error[:, :, None] * error[:, None, :]
    mixed = np.einsum("eij,rijsbmt->resbmt", joint, totals)
    rate = mixed / (100 * 36 * 50 * 2)
    # Direct responses are used on both early tickets, never their predictions.
    return np.where(rank < 2, (1 - NOISE / 10)[None, :, None, None, None, None], rate)


def expected(choice, index, rank, first, previous):
    rate = rates(choice, index, rank, first)
    means = np.stack([rate[..., rank < n].mean(-1) for n in LENGTHS])
    baseline = read(previous, "rate", (2, 5, 5, 5, 2, 15, 256))[0, 1, 0]

    def gaps(keep):
        old = baseline[..., keep].mean(-1)
        new = rate[0, 0][..., keep].mean(-1)
        # At full length each ticket has probability 2/32 of being sampled.
        # The same inclusion law applies after leaving out one entire group.
        random_two = (30 * old[4] + 2) / 32
        paid = np.concatenate([old[:4], random_two[None], new])
        best_direct = np.take(paid, DIRECT, axis=2).max((0, 2))
        return np.column_stack(
            [
                new[0, :, 9] - old[3, :, 9],
                old[0, :, 9] - new[:, :, 9].max(0),
                old[0, :, 9] - best_direct,
            ]
        )

    return {
        "rate": rate,
        "mean": means,
        "delta": gaps(np.ones(256, dtype=bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
    }


def verify(data, fixed, stream, previous, policy, score):
    index = data["index"]
    rank, first = replay(index, stream, policy)
    want = expected(fixed["choice"], index, rank, first, previous)
    errors = {}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = diff.max(-1) if key == "rate" else diff
    worst = max(v.max() for v in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect feedback outcomes or policy comparisons")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(want["rate"].size),
        "means": np.asarray(want["mean"].size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.prev.DEST, PINS[7081])
    fixed = io.load(src.prev.file(7084, "policy"), PINS[7084])
    stream = io.load(src.stream.DEST, PINS[7087])
    previous = io.load(src.stream.file(7088, "score"), PINS[7088])
    policy = io.load(src.DEST, PINS[7093])
    score = io.load(src.file(7094, "score"), PINS[7094])
    return {
        "run": 7095,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7081, 7084, 7087, 7088, 7093, 7094)],
        "layout": "Reconstruct the two observed tickets per group and the three action rules. Count label, old-map and two independent call errors. Verify ticket expectations, four prefix lengths, paid controls and omitted-group differences.",
    }, verify(data, fixed, stream, previous, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
