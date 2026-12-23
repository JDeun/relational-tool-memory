"""Describe routing recovery around a hidden tool switch after scoring."""

import numpy as np
import rtm_repair_memodayroute_data as data
from rtm_repair_memodayroute_grade import ROUTES

PHASES = ("initial", "switch", "next1to3", "later")


def phases(changes):
    """Separate groups still in the initial state from revisits to it."""
    if changes.ndim != 2 or changes.dtype.kind != "b":
        raise ValueError("Expected a matrix of source transitions")
    g, t = changes.shape
    last = np.maximum.accumulate(
        np.column_stack((np.zeros(g, dtype=int), changes * np.arange(1, t + 1))), axis=1
    )
    age = np.arange(t + 1) - last
    return np.select([last == 0, age == 0, age <= 3], [0, 1, 2], default=3)


def summarize(changes, selected, stale, choice, target):
    g, t = changes.shape
    time = t + 1
    n = g * 4 * time
    if (
        selected.shape != (n,)
        or selected.dtype.kind != "b"
        or not (selected.reshape(g, 4, time).sum(1) == 1).all()
    ):
        raise ValueError("Expected one query per tool pair and time")
    if (
        stale.shape != (3, n)
        or stale.dtype.kind != "b"
        or (stale[:, ~selected]).any()
        or choice.shape != (3, 2, 3, n)
        or target.shape != (n,)
    ):
        raise ValueError("Invalid matched query traces")
    label = np.repeat(phases(changes), 4, axis=0).ravel()
    answer = choice == target
    out = []
    for i in range(4):
        mask = selected & (label == i)
        out.append(
            (
                int(mask.sum()),
                (~stale[:, mask]).sum(1),
                answer[..., mask].sum(axis=(2, 3)),
            )
        )
    return out


def report():
    seed, streams, length, *_ = data.TEST
    rng = np.random.default_rng(seed + 2)
    rng.integers(2, size=streams // 4)
    changed = rng.random((streams // 4, length - 1)) < 0.04
    selected = data.read(8511)["selected"][0]
    score = data.read(8516)
    choice = data.read(8515)["choice"][..., 0]
    rows = summarize(changed, selected, score["stale"], choice, score["target"])
    np.testing.assert_array_equal(
        sum(fresh for _, fresh, _ in rows), score["freshCounts"]
    )
    np.testing.assert_array_equal(sum(n for n, _, _ in rows), selected.sum())
    return rows


if __name__ == "__main__":
    print(
        "phase,route,queries,fresh,correct_qwen_three_seeds,correct_gemma_three_seeds"
    )
    for phase, (n, fresh, right) in zip(PHASES, report(), strict=True):
        for i, name in enumerate(ROUTES):
            print(phase, name, n, fresh[i], *right[i], sep=",")
