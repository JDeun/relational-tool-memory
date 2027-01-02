"""R7089. Check allocated calls on streams of distinct requests and prefix means."""

import numpy as np
import rtm_repair_pairaudit_policy as probes
import rtm_repair_streamcheck_policy as src
from rtm_repair_anchorkey_verify import read
from rtm_repair_pairaudit_verify import DEN, LABELS, NOISE, frequencies
from rtm_repair_unique_verify import DIRECT

io, PINS = src.io, src.PINS
DEST = src.file(7089, "verify")
LENGTHS = (4, 8, 16, 32)


def positions(index):
    """Find arrival rank independently for each operation pair."""
    if (
        index.shape != (256, 4)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], np.arange(8)).all()
        or not np.isin(index[:, 1:3], (0, 1)).all()
    ):
        raise ValueError("Malformed stream index")
    rank = np.empty(256, dtype=int)
    for g in range(8):
        selected = np.flatnonzero(index[:, 0] == g)
        if selected.size != 32:
            raise ValueError("Unequal stream lengths")
        rank[selected] = np.arange(32)
    return rank


def replay(data, policy):
    """Rerun the R7078 observations and compare both orientations with R7081."""
    index = data["index"]
    rank = positions(index)
    if not np.array_equal(policy["position"], rank) or not np.array_equal(
        policy["calls"], [2, 2, 2, 2, 0, 2]
    ):
        raise ValueError("Changed position or call budget")
    actual = probes.observe(data)
    actual["states"] = LABELS
    actual["plan"] = probes.decisions(actual["observed"], actual["diagnosis"])
    for key, value in actual.items():
        if not np.array_equal(value, policy[key]):
            raise ValueError(f"Incorrect {key} in replay")
    if (
        not np.array_equal(actual["parsed"], data["example"])
        or len(set(actual["parsed"][:, 0])) != 256
    ):
        raise ValueError("Incorrect or repeated live example")
    history = data["historyExample"].reshape(8, 2, 2, 2, 2)
    signs = np.array([[1], [-1]])
    if (
        not np.array_equal(actual["historyReply"], history[:, 0, :, :, 1])
        or not np.array_equal(actual["diagnosticReply"], data["outputs"][:, 0, :, 2:])
        or not np.array_equal(
            actual["liveChoice"], signs * (1 - 2 * index[:, 2].astype(int))
        )
    ):
        raise ValueError("Incorrect endpoint response or live label")
    return rank


def rates(choice, index, rank):
    """Combine previous exact label frequencies with deterministic early inspections."""
    if choice.shape != (2, 4, 15, 256) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Invalid R7084 decisions")
    mass, _ = frequencies()
    # R7080 strategy 3 sampled two of eight. Here every ticket after the
    # first two uses exactly the same old orientation as the no-call rule.
    mass[:, :, :, 3] = mass[:, :, :, 4]
    target = 1 - 2 * index[:, 2].astype(int)
    alignment = choice.astype(np.int64) * target
    twice = np.stack([1 + alignment, 1 - alignment], axis=2)
    hits = np.tensordot(mass, twice, axes=((-2, -1), (1, 2)))
    english = index[:, 1] == 0
    hits[1, ..., english] = hits[0, ..., english]
    rate = hits / (2 * DEN)
    good = (10 - NOISE) / 10
    rate[:, :, :, 3] = np.where(
        rank < 2, good[None, None, :, None, None, None], rate[:, :, :, 4]
    )
    return rate


def aggregate(rate, keep, length):
    """Marginalize the two uniformly sampled distinct tickets at this prefix."""
    mean = rate[..., keep].mean(axis=-1)
    old = mean[:, :, :, 4]
    success = (10 - NOISE)[None, None, :, None, None] / 10
    random_two = (old * (length - 2) + success * 2) / length
    return np.concatenate([mean, random_two[:, :, :, None]], axis=3)


def gaps(main):
    """Compare strategy 0 with interventions using the same reader and all direct ones."""
    others = main[[1, 2, 3, 5]]
    direct = np.take(main, DIRECT, axis=2)
    active = direct[[0, 1, 2, 3, 5]]
    focus = main[0, :, 9]
    return np.column_stack(
        [
            focus - others[:, :, 9].max(0),
            focus - direct[0].max(1),
            focus - active.max((0, 2)),
        ]
    )


def expected(choice, index, rank):
    rate = rates(choice, index, rank)
    mean = np.stack([aggregate(rate, rank < n, n) for n in LENGTHS])
    leave = np.stack(
        [gaps(aggregate(rate, index[:, 0] != g, 32)[0, 1, 0]) for g in range(8)]
    )
    language = np.stack(
        [aggregate(rate, index[:, 1] == lang, 32)[:, 1, 0] for lang in (0, 1)], axis=1
    )
    return {
        "rate": rate,
        "mean": mean,
        "delta": gaps(mean[-1, 0, 1, 0]),
        "leave": leave,
        "language": language,
    }


def verify(data, previous, policy, score):
    rank = replay(data, policy)
    want = expected(previous["choice"], data["index"], rank)
    errors = {}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = diff.max(-1) if key == "rate" else diff
    worst = max(v.max() for v in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect outcomes, prefix means or comparisons")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(want["rate"].size),
        "means": np.asarray(want["mean"].size),
        "responses": np.asarray(
            sum(
                policy[k].size for k in ("historyReply", "diagnosticReply", "liveReply")
            )
        ),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.prev.DEST, PINS[7081])
    previous = io.load(src.prev.file(7084, "policy"), PINS[7084])
    policy = io.load(src.DEST, PINS[7087])
    score = io.load(src.file(7088, "score"), PINS[7088])
    return {
        "run": 7089,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7081, 7084, 7087, 7088)],
        "layout": "Replay both orientations of all probes and check within-group positions. Rebuild ticket rates with the first two live checks. Average each prefix and independently integrate the two uniformly sampled live checks. Compare full, excluded-group and language results.",
    }, verify(data, previous, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
