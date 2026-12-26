"""R9013. Audit the fixed first reference bank and four cumulative workloads."""

import numpy as np
import rtm_repair_memodaypacked_data as data
from rtm_repair_memodayaxis_verify import _general
from rtm_repair_memodaypairedhint_verify import _energy, _panel

SHAPE = (6, 4, 64, 4)
CONTROLS = (0, 2, 3, 4, 5)


def _accuracy(pred, target):
    hits = np.zeros((2, 6, 4), dtype=np.int64)
    groups = np.zeros((2, 6, 8), dtype=np.int64)
    for i in range(64):
        correct = pred[:, :, :, i] == target[:, i]
        per_world = np.count_nonzero(correct, axis=-1)
        hits += per_world
        groups[:, :, i // 8] += per_world.sum(axis=-1)
    totals = hits.cumsum(axis=-1)
    np.testing.assert_array_equal(totals[..., -1], groups.sum(axis=-1))
    differences = np.concatenate(
        (groups[:, 1:2] - groups, groups[:, 2:3] - groups[:, :1]), axis=1
    )
    draws = np.random.default_rng(900707).integers(8, size=(4096, 8))
    weights = np.stack([np.count_nonzero(draws == i, axis=1) for i in range(8)])
    ordered = np.sort(differences @ weights, axis=-1)
    ci = np.empty((2, 7, 2))
    for k, tail in enumerate((1, 39)):
        i, rem = divmod((len(draws) - 1) * tail, 40)
        ci[..., k] = ((40 - rem) * ordered[..., i] + rem * ordered[..., i + 1]) / 40
    return {
        "hits": totals,
        "delta": totals[:, 1:2, -1] - totals[:, :, -1],
        "ci": ci[:, :6],
        "lateDelta": totals[:, 2, -1] - totals[:, 0, -1],
        "lateCI": ci[:, 6],
    }


def _cost(row, hits):
    setup = _panel(row["setupMs"], (2, 5), "fiu", "setupMs")
    setup_peak = _panel(row["setupPeak"], (2, 5), "iu", "setupPeak")
    setup_tokens = _panel(row["setupTokens"], (2, 5), "iu", "setupTokens")
    setup_mj = _energy(row["setupMJ"], (2, 5, 2), "setupMJ")
    gates = _panel(row["gate"], (2, 5, 64), "b", "gate")
    wall = _panel(row["wallMs"], SHAPE, "fiu", "wallMs")
    peak = _panel(row["peakExtra"], SHAPE, "iu", "peakExtra")
    tokens = _panel(row["tokens"], SHAPE, "iu", "tokens")
    _panel(row["early"], SHAPE, "biu", "early", binary=True)
    energy = _energy(row["mJ"], (6, 32, 2), "mJ")
    if not all(x.all() for x in (setup, setup_tokens, wall, tokens, hits)):
        raise ValueError("Positive timings, tokens and hits required at all prefixes")
    medians = np.array([sorted(x.tolist())[2] for x in setup])
    diff = np.count_nonzero(gates[0, 0] != gates[1, 0])
    elapsed = np.empty((6, 4))
    joules = np.empty_like(elapsed)
    p95 = np.empty(6)
    high = np.empty(6, dtype=np.int64)
    for k in range(6):
        use_bank = k not in (0, 4)
        high[k] = max(int(peak[k].max()), int(setup_peak[1, 0]) if use_bank else 0)
        ordered = sorted(wall[k].ravel().tolist())
        rank = 0.95 * (len(ordered) - 1)
        i = int(rank)
        p95[k] = ordered[i] + (rank - i) * (ordered[i + 1] - ordered[i])
        # The first width-16 repetition is charged once, even on the last pass.
        mj = setup_mj[5] if use_bank else 0
        service_ms = 0.0
        for w in range(4):
            start = k * 32 + 8 * w
            mj += sum(energy[start : start + 8])
            service_ms += wall[k, w].sum(dtype=np.float64)
            elapsed[k, w] = service_ms + (setup[1, 0] if use_bank else 0)
            joules[k, w] = mj / (1000 * hits[k, w])
    return {
        "setupMedian": medians,
        "gateDiff": diff,
        "packed": medians[1] <= 0.5 * medians[0] and diff <= 2,
        "wallMs": elapsed,
        "peak": high,
        "p95": p95,
        "goodput": 1000 * hits / elapsed,
        "joulesPerCorrect": joules,
    }


def check(raw, lock, target, expected):
    if len(raw) != 2:
        raise ValueError("Two captures required")
    pred = _panel(lock["pred"], (2, *SHAPE), "biu", "pred", binary=True)
    _panel(target, (4, 64, 4), "biu", "target", binary=True)
    own = _panel(lock["ownChanges"], (2,), "iu", "ownChanges")
    if np.any(own > 64):
        raise ValueError("Too many own-address changes")
    measured = _accuracy(pred, target)
    rows = [_cost(row, hits) for row, hits in zip(raw, measured["hits"], strict=True)]
    cost = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    general = _general(raw)
    speed = cost["goodput"][:, :, -1]
    late = (
        (measured["lateDelta"] >= 8)
        & (measured["lateCI"][:, 0] > 0)
        & (speed[:, 2] > speed[:, 0])
    )
    better = general["preserved"] & (own > 0)
    efficient = np.ones(2, dtype=bool)
    for arm in CONTROLS:
        better &= (
            (measured["delta"][:, arm] >= 8)
            & (measured["ci"][:, arm, 0] > 0)
            & (speed[:, 1] > speed[:, arm])
        )
        efficient &= (
            (cost["p95"][:, 1] <= cost["p95"][:, arm])
            & (cost["peak"][:, 1] <= cost["peak"][:, arm])
            & (
                cost["joulesPerCorrect"][:, 1, -1]
                <= cost["joulesPerCorrect"][:, arm, -1]
            )
        )
    checked = (
        measured
        | cost
        | general
        | {"latePass": late, "better": better, "efficient": better & efficient}
    )
    if expected.keys() != checked.keys():
        raise ValueError("Missing or unexpected R9012 field")
    for key, value in checked.items():
        np.testing.assert_equal(expected[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                expected[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(
                expected[key], value, strict=True, err_msg=key
            )
    return checked


def report():
    target = data.labels(data.read(9007)["seeds"])
    qwen, gemma, lock, score = map(data.read, range(9009, 9013))
    checked = check([qwen, gemma], lock, target, score)
    return {
        "run": 9013,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9007, 9009, 9010, 9011, 9012)],
        "layout": (
            "Eight paired policy groups across four worlds. Recounted 256, 512, "
            "768 and 1024 requests, charging first width-16 setup once where used. "
            "General questions and intervention diagnostics are scored separately."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{
            k: checked[k]
            for k in ("packed", "latePass", "preserved", "better", "efficient")
        },
    }


if __name__ == "__main__":
    data.io.save(data.file(9013, "verify"), *report())
