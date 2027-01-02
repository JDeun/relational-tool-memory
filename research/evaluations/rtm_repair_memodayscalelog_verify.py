"""R9332. Replay signed history totals and independently audit correction costs."""

import numpy as np
import rtm_repair_memodayscalelog_data as m
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal


def _schema(bank, raw):
    for key, shape, dtype in (
        ("route", (32, 2), np.int32),
        ("keys", (4096, 32, 2), np.int32),
        ("actions", (4096, 32, 2), np.int8),
        ("sizes", (3,), np.int64),
        ("rows", (3, 8, 8), np.int64),
        ("addresses", (3, 8, 8), np.int64),
    ):
        if bank[key].shape != shape or bank[key].dtype != dtype:
            raise ValueError(f"Invalid evidence array {key}")
    for key, shape in (
        ("wall", (32, 3, 2, 9)),
        ("cpu", (32, 3, 2, 9)),
        ("order", (32, 6)),
        ("totals", (32, 3, 2, 9, 2, 32)),
        ("bytes", (32, 3, 2)),
    ):
        if raw[key].shape != shape or raw[key].dtype != np.int64:
            raise ValueError(f"Invalid scan measurement {key}")
    if (raw["wall"] <= 0).any() or (raw["cpu"] <= 0).any():
        raise ValueError("Expected positive elapsed and CPU durations")
    rng = np.random.default_rng(933001)
    for order in raw["order"]:
        eq(order, rng.permutation(6))
    eq(bank["sizes"], [16, 256, 4096])
    for key in ("rows", "addresses"):
        eq(bank[key][:, ::2], bank[key][:, 1::2])
    edits = np.random.default_rng(932902)
    for i, n in enumerate(bank["sizes"]):
        for step in range(0, 8, 2):
            rows = bank["rows"][i, step]
            eq(rows[:4], edits.integers(n - 8, size=4))
            eq(rows[4:], n - 8 + edits.integers(8, size=4))
            eq(bank["addresses"][i, step], edits.choice(32, size=8, replace=False))


def _history(bank):
    """Join both source keys at each address, independently of physical order."""
    route, keys, actions = bank["route"], bank["keys"], bank["actions"]
    if np.any(route[:, 0] == route[:, 1]):
        raise ValueError("Ambiguous route endpoints")
    if not np.isin(actions, (0, 1)).all() or not (actions.sum(axis=-1) == 1).all():
        raise ValueError("Expected complementary action bits")
    matches = keys[..., None] == route[None, :, None, :]
    eq(matches.sum(-1), 1)
    eq(matches.sum(-2), 1)
    joined = (matches * actions[..., None]).sum(-2, dtype=np.int64)
    signed = joined[..., 1] - joined[..., 0]

    # R9323 gives both institutions the same keys and opposite source signs.
    source = np.random.default_rng(932302)
    codes = source.choice(10**6, (16, 2), replace=False)
    eq(route, np.vstack((codes, codes)))
    first = 1 - 2 * source.integers(2, size=16)
    truth = np.concatenate((first, -first))
    history = np.random.default_rng(932901)
    swapped = history.integers(2, size=(4096, 32), dtype=np.int8)
    eq(matches[..., 0, 1], swapped)
    eq(signed != truth, history.random((4096, 32)) < 0.2)
    return signed


def _replay(bank, raw):
    signed = _history(bank)
    storage = np.empty((3, 2), np.int64)
    for size, n in enumerate(bank["sizes"]):
        history = signed[-n:].copy()
        expected = np.empty((9, 2, 32), np.int64)
        for step in range(9):
            if step:
                rows = bank["rows"][size, step - 1]
                addresses = bank["addresses"][size, step - 1]
                if (
                    (rows < 0).any()
                    or (rows >= n).any()
                    or (addresses < 0).any()
                    or (addresses >= 32).any()
                    or np.unique(addresses).size != 8
                    or np.count_nonzero(rows >= n - 8) != 4
                ):
                    raise ValueError(
                        "Expected eight addresses, four recent and four older cells"
                    )
                # Complementing both observations negates their signed difference.
                history[rows, addresses] *= -1
            if step % 2 == 0:
                eq(history, signed[-n:])
            expected[step, 0] = history.sum(0)
            expected[step, 1] = history[-8:].sum(0)
        recorded = raw["totals"][:, size]
        eq(recorded, np.broadcast_to(expected, recorded.shape))
        base = (
            bank["route"].nbytes
            + bank["keys"][-n:].nbytes
            + bank["actions"][-n:].nbytes
        )
        storage[size] = base, base + expected[0].nbytes
    eq(raw["bytes"], np.broadcast_to(storage, raw["bytes"].shape))
    return storage


def _summary(raw, storage):
    wall = raw["wall"]
    # Sum within a round first. A bootstrap draw carries every arm, size and
    # correction together, preserving the original timing pairs.
    cycles = np.stack([wall.sum(-1), wall[..., 1:].sum(-1)], axis=-1)
    aggregate = cycles.sum(0)
    scan, incremental = aggregate[:, 0], aggregate[:, 1]
    saving = (scan - incremental) / scan
    draws = np.random.default_rng(933101).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(row, minlength=32) for row in draws])
    sample = (counts @ cycles.reshape(32, -1)).reshape(4096, 3, 2, 2)
    ordered = np.sort((sample[:, :, 0] - sample[:, :, 1]) / sample[:, :, 0], axis=0)
    ci = np.stack([_percentile(ordered, q, 40) for q in (1, 39)], axis=-1)
    adopt = (
        (5 * incremental[-1] <= 4 * scan[-1]).all()
        and (ci[-1, :, 0] > 0).all()
        and (storage[:, 1] - storage[:, 0] <= 512).all()
    )
    return {
        "meanUs": wall.sum(0) / 32000,
        "p95Us": _percentile(np.sort(wall, axis=0), 19, 20) / 1000,
        "cpuUs": raw["cpu"].sum(0) / 32000,
        "cycleUs": aggregate[..., 0] / 32000,
        "updateUs": aggregate[..., 1] / 32000,
        "bytes": storage,
        "saving": saving,
        "ci": ci,
        "exact": np.asarray(True),
        "adopt": np.asarray(adopt),
    }


def check(bank, raw, score):
    _schema(bank, raw)
    storage = _replay(bank, raw)
    expected = _summary(raw, storage)
    for key, value in expected.items():
        actual = score[key]
        if actual.shape != value.shape or actual.dtype != value.dtype:
            raise ValueError(f"Invalid scan summary {key}")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, value, atol=1e-12, rtol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            eq(actual, value, err_msg=key)
    return {"reproduced": np.asarray(True), "adopt": score["adopt"]}


def report():
    return {
        "run": 9332,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9329, 9330, 9331)],
        "layout": "Rejoined raw evidence and rescanned total and recent history after every edit and restoration. Verified retained bytes, clock summaries and paired cycle and update savings.",
    }, check(m.read(9329), m.read(9330), m.read(9331))


if __name__ == "__main__":
    m.io.save(m.file(9332, "verify"), *report())
