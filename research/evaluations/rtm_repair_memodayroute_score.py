"""R8516. Compare 36 frozen readers on three routes through the same tool worlds."""

import sqlite3

import numpy as np
import rtm_repair_memodayflow_store as store
import rtm_repair_memodaymix_grade as branch
import rtm_repair_memomatrix_data as matrix
from rtm_repair_memodayflow_score import _regimes
from rtm_repair_memodaypair_plan import plan
from rtm_repair_memodayroute_grade import (
    ARMS,
    CONTRASTS,
    ROUTES,
    SEED,
    SOURCE_CONTRASTS,
    grade,
)
from rtm_repair_memodaythird_plan import plan as allocate


def _sources(seed, streams, length, route, selected):
    """Replay shared source states and one uniform variate per tool and order."""
    n = streams * length
    if (
        route.shape != (len(ROUTES), n)
        or route.dtype != np.int64
        or (route[:, ~selected] != -1).any()
        or not np.isin(route[:, selected], (0, 1)).all()
    ):
        raise ValueError("Invalid tool route or request outside the shared budget")
    rng = np.random.default_rng(seed + 2)
    start = rng.integers(2, size=streams // 4)
    flips = rng.random((streams // 4, length - 1)) < 0.04
    state = np.column_stack((start, flips)).cumsum(axis=1) % 2
    per_order = np.repeat(state, 4, axis=0).ravel()
    uniform = rng.random((2, n))
    rows = np.flatnonzero(selected)
    chosen = route[:, rows]
    risk = np.where(per_order[rows] == chosen, 0.02, 0.98)
    stale = np.zeros_like(route, dtype=bool)
    stale[:, rows] = uniform[chosen, rows] < risk
    return stale


def evaluate(data, base):
    frozen = data.read(base + 4)
    choice = frozen["choice"]
    seed, streams, length, switch, _, _ = data.TEST
    n = streams * length
    if (
        choice.shape != (len(ROUTES), len(data.MODELS), 3, n, len(ARMS))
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
    panel = {
        "a": world["a"],
        "h": world["h"],
        "item": item,
        "korean": korean,
        "probes": probes,
        "receipts": np.take_along_axis(days, probes, axis=1),
        "previous": previous,
    }
    for key, expected in panel.items():
        np.testing.assert_array_equal(public[key], expected, err_msg=key, strict=True)

    # The reconstructed two-receipt panel fixes all allocations independently
    # of the third receipts. A missing read is encoded as -1 on every arm.
    allocation = allocate(panel, length)
    for key, expected in allocation.items():
        np.testing.assert_array_equal(public[key], expected, err_msg=key, strict=True)
    selected = allocation["selected"][0]
    sku = allocation["sku"]
    current = days[rows, sku]
    archived = public["h"][rows, sku]
    observations = data.read(base + 1)
    stale = _sources(seed, streams, length, observations["route"], selected)
    changed = stale & (current != archived)
    extra = np.where(selected, np.where(stale, archived, current), -1).astype(np.int64)
    np.testing.assert_array_equal(observations["extra"], extra[:, None, :], strict=True)
    trust, fixed = observations["trust"], observations["fixed"]
    for probability in (trust, fixed):
        if (
            probability.shape != (len(ROUTES), n)
            or probability.dtype != np.float64
            or not ((probability >= 0) & (probability <= 1)).all()
            or probability[:, ~selected].any()
        ):
            raise ValueError("Invalid recorded source probabilities")
    for name in ("trainExtra", "testExtra"):
        post = frozen[name]
        if (
            post.shape != (len(ROUTES), 3, n, 4)
            or not ((post >= 0) & (post <= 1)).all()
        ):
            raise ValueError(f"Invalid {name} forecast")
        np.testing.assert_allclose(post.sum(axis=-1), 1, atol=1e-12, rtol=0)
        for arm in (1, 2):
            np.testing.assert_array_equal(
                post[:, arm, ~selected], post[:, 0, ~selected]
            )
    np.testing.assert_array_equal(frozen["testExtra"][:, 0], frozen["filter"])
    scores = [
        branch.grade(
            choice[j], target, age, selected, stale[j], changed[j], trust[j], fixed[j]
        )
        for j in range(len(ROUTES))
    ]
    supplementary = {
        "branch_" + key: np.stack([s[key] for s in scores]) for key in scores[0]
    }
    return {
        "run": base + 5,
        "registration": data.REG,
        "sources": [data.PINS[base + k] for k in (0, 1, 4)],
        "models": data.MODELS,
        "seeds": [seed, seed + 1, seed + 2, SEED],
        "sqlite": sqlite3.sqlite_version,
        "arms": ARMS,
        "routes": ROUTES,
        "subsets": branch.SUBSETS,
        "branchContrasts": branch.CONTRASTS,
        "branchSeed": branch.SEED,
        "sourceContrasts": SOURCE_CONTRASTS,
        "contrasts": CONTRASTS,
        "layout": (
            "Counts by route, backbone, training seed and reader. The first 12 "
            "contrasts subtract rotation and streak from adaptive routing for six "
            "readers. Seven more compare adaptive mixture with other readers on "
            "the same route. Source effects use only queried orders and compare "
            "fresh gains and reductions of stale replies that changed the day. "
            "All comparisons resample matched quartets. Supplementary branch_ "
            "arrays repeat the original seven-subset analysis for each route."
        ),
    }, {
        "target": target,
        "exception": exception,
        "state": state,
        "fork": fork,
        "age": age,
        "stale": stale,
        "changed": changed,
        **grade(choice, target, selected, stale, changed),
        **supplementary,
    }


def report():
    import rtm_repair_memodayroute_data as data

    return evaluate(data, 8511)


if __name__ == "__main__":
    import rtm_repair_memodayroute_data as data

    data.io.save(data.file(8516, "score"), *report())
