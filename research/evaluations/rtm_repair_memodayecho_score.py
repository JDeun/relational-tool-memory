"""R8502. Reopen the held-out delivery streams after freezing all 28 readers."""

import sqlite3

import numpy as np
import rtm_repair_memodayecho_data as data
import rtm_repair_memodayflow_store as store
import rtm_repair_memomatrix_data as matrix
from rtm_repair_memodayecho_grade import ARMS, CONTRASTS, SEED, SUBSETS, grade
from rtm_repair_memodayflow_score import _regimes
from rtm_repair_memodaypair_plan import plan
from rtm_repair_memodaythird_plan import plan as allocate


def evaluate(data, base):
    frozen = data.read(base + 4)
    choice = frozen["choice"]
    seed, streams, length, switch, _, _ = data.TEST
    n = streams * length
    if (
        choice.shape != (len(data.MODELS), 3, n, len(ARMS))
        or choice.dtype.kind not in "iu"
        or (choice < 0).any()
        or (choice > 3).any()
    ):
        raise ValueError("Missing or invalid frozen day predictions")

    public = data.read(base)
    world = matrix.simulate(seed, n, True)
    fork, item, korean = store._schedule(*data.TEST)
    state, age = _regimes(seed, streams, length, switch)
    rows = np.arange(n)
    days = world["y"][rows, fork]
    target = days[rows, item]
    exception = world["h"][rows, item] != world["a"][rows, world["b"], item]

    tree = plan(world["a"], world["h"])
    first = tree["first"]
    second = tree["second"][rows, days[rows, first]]
    probes = np.column_stack((first, second))
    previous = np.roll(target, 1)
    previous[::length] = -1
    replay = {
        "a": world["a"],
        "h": world["h"],
        "item": item,
        "korean": korean,
        "probes": probes,
        "receipts": np.take_along_axis(days, probes, axis=1),
        "previous": previous,
    }
    for key, expected in replay.items():
        np.testing.assert_array_equal(public[key], expected, err_msg=key, strict=True)

    # The reconstructed two-receipt panel fixes all allocations independently
    # of the third receipts. A missing read is encoded as -1 on every arm.
    allocation = allocate(replay, length)
    for key, expected in allocation.items():
        np.testing.assert_array_equal(public[key], expected, err_msg=key, strict=True)
    selected = allocation["selected"][:1]
    sku = allocation["sku"]
    current = days[rows, sku]
    archived = public["h"][rows, sku]
    # Draw over all orders in stream-major order, then mask unqueried rows.
    # An archived response can coincide with the value returned by a live read.
    stale = selected[0] & (np.random.default_rng(seed + 2).random(n) < 0.5)
    changed = stale & (current != archived)
    extra = np.where(selected, np.where(stale, archived, current), -1).astype(np.int64)
    np.testing.assert_array_equal(data.read(base + 1)["extra"], extra, strict=True)
    for name in ("trainExtra", "testExtra"):
        post = frozen[name]
        if post.shape != (2, n, 4) or not ((post >= 0) & (post <= 1)).all():
            raise ValueError(f"Invalid {name} forecast")
        np.testing.assert_allclose(post.sum(axis=-1), 1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(post[1, ~selected[0]], post[0, ~selected[0]])
    np.testing.assert_array_equal(frozen["testExtra"][0], frozen["filter"])
    return {
        "run": base + 5,
        "registration": data.REG,
        "sources": [data.PINS[base + k] for k in (0, 1, 4)],
        "models": data.MODELS,
        "seeds": [seed, seed + 1, seed + 2, SEED],
        "sqlite": sqlite3.sqlite_version,
        "arms": ARMS,
        "subsets": SUBSETS,
        "contrasts": CONTRASTS,
        "layout": (
            "Counts by subset, backbone, seed and reader. Switched covers the first "
            "four orders after a change. Exact switch covers the change itself. "
            "Both exclude stream origins. Stale and fresh partition the selected "
            "orders by source. Changed includes only stale replies differing from "
            "the current day. Rates average three seeds. The first ten contrasts "
            "compare the guarded internal reader with its controls. The "
            "last two measure prevented damage and lost repairs per eligible order. "
            "Each resampled group contains four streams sharing a diagnostic budget."
        ),
    }, {
        "target": target,
        "exception": exception,
        "state": state,
        "fork": fork,
        "age": age,
        "stale": stale,
        "changed": changed,
        **grade(choice, target, age, selected[0], stale, changed),
    }


def report():
    return evaluate(data, 8497)


if __name__ == "__main__":
    data.io.save(data.file(8502, "score"), *report())
