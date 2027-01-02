"""R7104. Replay observations and count decisions under stable and reversed quality."""

from math import comb

import numpy as np
import rtm_repair_sourceaudit_policy as src
from rtm_repair_tagbank_tools import execute
from rtm_repair_tagbank_verify import validate

io, PINS = src.io, src.PINS
DEST = src.file(7104, "verify")
QUALITY = np.arange(1, 10, 2)
NOISE = np.array([0, 1, 2, 3, 5])


def rules():
    """Use integer odds for comparison with 3:1, 1:3 and even odds."""

    def selective(a, b):
        return int(a >= 3 * b) - int(b >= 3 * a)

    actions = np.empty((5, 2, 7), dtype=int)
    probability = np.empty((5, 2))
    for count, same in np.ndindex(5, 2):
        prior = (count + 1, 5 - count)
        a, b = prior[0] * 4**same, prior[1] * 4 ** (1 - same)
        probability[count, same] = a / (a + b)
        actions[count, same] = (
            selective(a, b),
            2 * same - 1,
            1 if a >= b else -1,
            1,
            0,
            selective(*prior),
            1,
        )
    return actions, probability


def replay(data, policy):
    # Validate executes both operations for each history and live request.
    validate(data)
    history = data["historyExample"][:, 1].reshape(8, 2, 2, 2).swapaxes(2, 3)
    index = data["index"]
    live = np.array(
        [
            [execute(g, s, x) for s in (0, 1)]
            for (g, _, _), (x, _) in zip(index, data["example"], strict=True)
        ]
    ).T
    actions, posterior = rules()
    records = {
        "action": actions,
        "historyReply": history,
        "liveReply": live,
        "agree": np.broadcast_to(np.eye(2, dtype=bool), (8, 2, 2, 2, 2)),
        "liveChoice": (1 - 2 * index[:, 2].astype(int)) * np.array([[1], [-1]]),
        "calls": [1, 1, 1, 0, 0, 0, 1],
        "quality": QUALITY / 10,
        "noise": NOISE / 10,
    }
    for key, value in records.items():
        if not np.array_equal(policy.get(key), value):
            raise ValueError(f"Incorrect {key} in source audit")
    if np.max(_difference(policy, "posterior", posterior)) > 1e-12:
        raise ValueError("Incorrect posterior")


def frequencies():
    """Counts out of 10^6 for four past trials, one current label and one check."""
    table, _ = rules()
    totals = np.zeros((2, 5, 5, 7, 5), dtype=np.int64)
    for q, k, wrong, error in np.ndindex(5, 5, 2, 2):
        r = QUALITY[q]
        past = comb(4, k) * r**k * (10 - r) ** (4 - k)
        current = np.array([r, 10 - r])
        label = 10 - current if wrong else current
        reply = NOISE if error else 10 - NOISE
        weight = past * np.outer(label, reply)
        act = table[k, int(error == wrong)]
        used = act * (1 - 2 * wrong)
        event = np.column_stack([act == 1, act == -1, act == 0, used == 1, used == -1])
        totals[:, q] += weight[..., None, None] * event
    return totals


def expected(choice, index):
    if choice.shape != (2, 6, 11, 128) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Invalid reader decisions")
    truth = 1 - 2 * index[:, 2].astype(int)
    hit = 1 + choice.astype(np.int64) * truth
    # Two possible uncertain variants, with two points per success and one per tie.
    points = np.stack([2 * hit[:, 0], hit[:, 2] + hit[:, 3], hit[:, 4] + hit[:, 5]])
    counts = frequencies()
    rate = np.einsum("...s,sbmt->...bmt", counts[..., [3, 4, 2]], points) / 4_000_000
    direct = (10 - NOISE)[None, None, :, None, None, None] / 10
    rate[:, :, :, 6] = (7 * rate[:, :, :, 6] + direct) / 8
    primary = rate[0, :, 2].mean(0)

    def gaps(keep):
        mean = primary[..., keep].mean(-1)
        controls = np.delete(mean, (2, 10), axis=2)
        baseline = np.column_stack(
            [
                mean[1, :, 2],
                mean[1:, :, 2].max(0),
                controls[0].max(1),
                controls.max((0, 2)),
            ]
        )
        return mean[0, :, 2, None] - baseline

    return {
        "rate": rate,
        "usage": counts / 1_000_000,
        "delta": gaps(np.ones(128, dtype=bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
    }


def _difference(record, key, expected):
    actual = record.get(key)
    if (
        not isinstance(actual, np.ndarray)
        or actual.shape != expected.shape
        or actual.dtype.kind not in "iuf"
        or not np.isfinite(actual).all()
    ):
        raise ValueError(f"Malformed {key} in source audit")
    return np.abs(actual - expected)


def verify(data, fixed, policy, score):
    replay(data, policy)
    want = expected(fixed["choice"], data["index"])
    errors = {}
    for key, value in want.items():
        diff = _difference(score, key, value)
        errors[key + "Error"] = diff.max(-1) if key == "rate" else diff
    worst = max(e.max() for e in errors.values())
    if worst > 1e-12:
        raise ValueError("Incorrect source audit outcomes or policy comparisons")
    restored = fixed["passed"]
    if restored.shape != (2,) or restored.dtype.kind != "b":
        raise ValueError("Invalid restoration checks")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(want["rate"].size),
        "restored": restored,
        "passed": np.asarray(restored.all()),
    }


def report():
    data = io.load(src.prev.DEST, PINS[7096])
    fixed = io.load(src.prev.file(7099, "policy"), PINS[7099])
    policy = io.load(src.DEST, PINS[7102])
    score = io.load(src.file(7103, "score"), PINS[7103])
    return {
        "run": 7104,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7096, 7099, 7102, 7103)],
        "layout": "Replay past and live replies and reconstruct all actions from integer odds. Count past matches, current labels and check errors. Verify usage, per-request expectations, controls, omitted-group gaps and carry forward R7099 restoration.",
    }, verify(data, fixed, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
