"""R7369. Independently replay candidate discovery, interventions and query masses."""

from collections import Counter

import numpy as np
from rtm_repair_rulefresh_tools import _ORDER
from rtm_repair_ruleprobe_verify_programs import _programs


def _answers(group, x):
    """Evaluate both latent tools directly, away from candidate selection."""
    rows = [tuple(map(int, row.split())) for row in x.split("|")]
    lines = rows if group < 4 else list(zip(*rows, strict=True))
    pairs = []
    for a, b, c in lines:
        low, median, high = sorted((a, b, c))
        pairs.append(
            ((low, a), (high, c), (median, b), (high - low, abs(a - c)))[group % 4]
        )
    return tuple(
        " ".join(f"{pairs[i][world]:03d}" for i in _ORDER[group][0]) for world in (0, 1)
    )


def _infer(anchor, probes):
    # Retain all programs, including distinct rules with identical outputs.
    valid = set(range(120))
    for x, y in anchor:
        valid.intersection_update(
            i for i, value in enumerate(_programs(x)) if value == y
        )
    if not valid:
        raise ValueError("No program compatible with both anchors")
    predictions = [_programs(x) for x in probes]
    costs = []
    for row in predictions:
        bins = Counter(row[i] for i in valid)
        costs.append(sum(n * n for n in bins.values()))
    return sorted(valid), predictions, costs


def _weights(valid, predictions, chosen, observed, history, first):
    bank = [_programs(x) for x in history[:2, 0]]
    candidates = []
    for i in valid:
        before = [row[i] for row in bank]
        if any(before[j] not in history[j::2, 1] for j in (0, 1)):
            continue
        bucket = sum((2 - j) * int(before[j] == history[first[j], 1]) for j in (0, 1))
        # Each branch sees only the requested tool's one returned value.
        factors = [
            4 if predictions[k][i] == observed[m, world] else 1
            for world in (0, 1)
            for m, k in enumerate(chosen)
        ]
        candidates.append((i, bucket, np.array([1, *factors])))
    return candidates


def _compare(actual, expected, name):
    if not np.array_equal(actual, expected):
        raise ValueError(f"Inconsistent {name}")


def replay(d):
    """Raise ValueError for any discrepancy in the recorded forward paths."""
    for key, shape in (
        ("anchor", (16, 2, 2)),
        ("probes", (16, 4)),
        ("collision", (16, 4)),
        ("chosen", (16, 3)),
        ("observed", (16, 3, 2)),
        ("historyExample", (64, 2)),
        ("reindex", (16, 2)),
        ("ticket", (128, 3)),
        ("mass", (7, 128, 4, 2)),
        ("truth", (2, 128)),
    ):
        if key not in d or np.shape(d[key]) != shape:
            raise ValueError(f"Invalid {key} layout")
    route = np.asarray(d.get("index"))
    if (
        route.ndim != 2
        or route.shape[0] != 128
        or route.shape[1] < 2
        or route.dtype.kind not in "iu"
        or not np.isin(route[:, 0], range(8)).all()
        or not np.isin(route[:, 1], (0, 1)).all()
        or d["reindex"].dtype.kind not in "iu"
    ):
        raise ValueError("Invalid routing or history indices")
    slots = route[:, :2] @ np.array([2, 1])
    random = np.random.default_rng(736904).integers(4, size=16)
    mass = np.zeros((7, 128, 4, 2), dtype=np.int64)
    truth = np.empty((2, 128), dtype=np.int8)
    for slot in range(16):
        group = slot // 2
        anchor = d["anchor"][slot]
        probes = d["probes"][slot]
        valid, predictions, collision = _infer(anchor, probes)
        for x, y in anchor:
            _compare(_answers(group, x), (y, y), "anchor")
        chosen = (0, random[slot], collision.index(min(collision)))
        _compare(d["collision"][slot], collision, "collision")
        _compare(d["chosen"][slot], chosen, "probe choice")
        observed = np.array([_answers(group, probes[k]) for k in chosen])
        _compare(d["observed"][slot], observed, "probe output")
        history = d["historyExample"][4 * slot : 4 * slot + 4]
        first = d["reindex"][slot].astype(int) - 4 * slot
        for j in (0, 1):
            if (
                first[j] not in (j, j + 2)
                or history[j, 0] != history[j + 2, 0]
                or history[j, 1] == history[j + 2, 1]
            ):
                raise ValueError("Invalid historical alternatives")
            _compare(
                history[j::2, 1], _answers(group, history[j, 0]), "history response"
            )
        candidates = _weights(valid, predictions, chosen, observed, history, first)
        for t in np.flatnonzero(slots == slot):
            x, a, b = d["ticket"][t]
            values = _programs(x)
            for i, bucket, weights in candidates:
                if values[i] in (a, b):
                    mass[:, t, bucket, int(values[i] == b)] += weights
            answers = _answers(group, x)
            if a == b or set(answers) != {a, b}:
                raise ValueError("Invalid ticket alternatives")
            truth[:, t] = [1 if value == a else -1 for value in answers]
    _compare(d["mass"], mass, "program mass")
    _compare(d["truth"], truth, "latent answers")
