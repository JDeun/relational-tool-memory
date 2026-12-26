"""R5958. Choose a single inspection and a contingent repair before executing codecs."""

from itertools import product

import numpy as np
import rtm_prefix_transfer_data as data

REG = "1ad278c0b8b6c55df395ee9b30d6242e0201d720"
DEST = data.file(5958, "dispatch-plan")
io = data.io
FAMILIES = ("zlib", "csv", "struct", "datetime")
STATES = ("AA", "AB", "BA", "BB")
PROBES = ("skip", "sender", "receiver", "loop")
ACTIONS = ("keep", "AtoB", "BtoA", "defer")
POLICIES = ("trust", "pool", "uniform", "skip", "loop", "oracle")
WORLDS = ("same", "flipped", "uniform")
STATUS = ("exact", "rejected", "silent", "defer")
COST = np.array([0, 100, 200, 65])
FEE = 6
COUNT = np.array([[8, 8, 2, 2], [8, 2, 8, 2], [4, 2, 2, 12]])
STEPS = np.array(list(product(range(4), repeat=3)))


def assumptions():
    sender, receiver = np.array(list(product(range(2), repeat=2))).T
    probe = np.stack(
        (np.zeros_like(sender), sender == 0, receiver == 0, sender == receiver)
    ).astype(int)
    good = np.array([0, 1, 2, 0])
    status = np.full((4, 4, 4), 1)
    status[2:] = 2
    status[:, :, 3] = 3
    status[:, np.arange(4), good] = 0
    return probe, status


def choose(probe, status, count, force=None):
    if (
        count.shape != (4,)
        or count.min() < 0
        or count.sum() != 20
        or count.dtype.kind not in "iu"
    ):
        raise ValueError("Expect 20 adjudicated histories")
    eligible = STEPS if force is None else STEPS[STEPS[:, 0] == force]
    k = eligible[:, 0]
    branch = probe[k]
    action = np.where(branch, eligible[:, 2, None], eligible[:, 1, None])
    values = COST[status[np.arange(4), action]] + FEE * (k[:, None] != 0)
    risk = values @ count
    j = risk.argmin()
    return eligible[j], int(risk[j]), values[j]


def report():
    probe, status = assumptions()
    uniform = np.full_like(COUNT, 5)
    worlds = np.stack((COUNT, COUNT[:, [0, 2, 1, 3]], uniform))
    shape = (len(POLICIES), 4, 3, 3)
    decisions = np.empty((*shape, 3), int)
    expected = np.empty(shape, int)
    risk = np.empty((*shape, 4), int)
    for m, f, h, w in np.ndindex(shape):
        counts = (
            COUNT[h],
            worlds[:2, h].sum(0) // 2,
            uniform[h],
            COUNT[h],
            COUNT[h],
            worlds[w, h],
        )[m]
        force = {3: 0, 4: 3}.get(m)
        decisions[m, f, h, w], expected[m, f, h, w], risk[m, f, h, w] = choose(
            probe, status[f], counts, force
        )
    np.testing.assert_array_equal(
        decisions[:-1], np.repeat(decisions[:-1, :, :, :1], 3, axis=3)
    )
    return {
        "run": 5958,
        "registration": REG,
        "families": FAMILIES,
        "worlds": WORLDS,
        "policies": POLICIES,
        "states": STATES,
        "probes": PROBES,
        "actions": ACTIONS,
        "status": STATUS,
        "axes": "decisions=policy,family,history,world,(probe,action if false,action if true). Only oracle sees world. Expected is numerator over 2000. Risk appends state and is measured in hundredths.",
    }, {
        "decisions": decisions,
        "expected": expected,
        "risk": risk,
        "counts": worlds,
        "probe": probe,
        "status": status,
        "cost": COST,
        "fee": np.asarray(FEE),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
