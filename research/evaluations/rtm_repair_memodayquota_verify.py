"""R8869. Replay equal-budget routes with balanced cyclic allocations."""

from math import fsum

import numpy as np
import rtm_repair_memodaylifetime_data as live
import rtm_repair_memodaynotice_data as notice
import rtm_repair_memodayquota_data as data
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile

eq = np.testing.assert_array_equal
READERS = [0, 2, 3, 4]
POLICY = np.arange(64)


def assignments(obs, routes):
    """Rotate a fixed-size block so every policy receives exactly k of 64 slots.

    This reproduces the uniform draw's inclusion probabilities for the additive
    totals. It is not a sample of the distribution of assignment-level ratios.
    """
    history = obs["histories"]
    _check(history, (64, 2, 3), "histories", codes=8)
    _check(obs["changed"], (64,), "changed", codes=2)
    match = history[:, :, :2] == history[:, :, 2:]
    eq(match.sum(-1), 1)
    stable = (obs["changed"] == 0) & (match[:, 0] & match[:, 1]).any(1)
    risk = ~stable
    eq(routes["uncertain"], risk.astype(np.int64), strict=True, err_msg="uncertain")

    selected = (POLICY - POLICY[:, None]) % 64 < risk.sum()
    table = np.zeros((64, 10, 64), dtype=np.int64)
    table[:, :4] = np.arange(4)[:, None]
    for reader in (1, 2, 3):
        table[:, reader + 3, risk] = reader
        table[:, reader + 6] = reader * selected
    eq((table[:, 4:] != 0).sum(-1), risk.sum())
    weights = np.stack([(table == arm).mean(0) for arm in range(4)], -1)
    eq(routes["weights"], weights, strict=True, err_msg="weights")
    return table, risk


def _differences(correct):
    # Every count retains all 64 rotations. The bootstrap never re-estimates
    # the uniform allocation probability from the sampled uncertainty labels.
    families = correct.reshape(10, 32, 8).sum(-1)
    net = families[4] - families[[7, 0, 5, 6]]
    draw = np.random.default_rng(886701).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(group, minlength=32) for group in draw])
    boot = np.sort(net @ counts.T, axis=1) / (64 * 256)
    ci = np.array([[_percentile(row, q) for q in (0.025, 0.975)] for row in boot])
    return net.sum(1) / (64 * 256), ci


def replay(table, risk, ep, raw, pred, truth):
    _check(pred, (6, 64, 4), "pred", codes=2)
    for name in ("wallMs", "tokens"):
        values = raw[name]
        eq(values.shape, (6, 64, 4))
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid {name}")
    seq = ep["sequence"]
    eq(np.sort(seq, axis=1), np.tile(np.arange(4), (64, 1)))
    reports = truth["truth"]
    eq(truth["target"], reports[POLICY, :, truth["source"]])
    selected = reports[POLICY, :, ep["choice"]]
    same = reports[..., 0] == reports[..., 1]
    eq(same.sum(1), 2)
    original = np.take_along_axis(pred[READERS], np.argsort(seq, axis=1)[None], axis=2)
    chosen = original[table, POLICY]
    correct = (chosen == truth["target"]).sum(0)
    faithful = (chosen == selected).sum(0)
    groups = (~risk, risk)
    agreement = (same, ~same)

    def split(x):
        grid = np.empty((10, 2, 2))
        for g, group in enumerate(groups):
            for a, match in enumerate(agreement):
                grid[:, g, a] = x[:, group[:, None] & match].sum(1) / 64
        return grid

    def total(key):
        # One branch per policy covers the entire series of four requests.
        sums = raw[key][READERS].sum(-1, dtype=np.float64)
        return np.array(
            [fsum(row.ravel()) / 64 for row in sums[table, POLICY].swapaxes(0, 1)]
        )

    grid = split(correct)
    follow = split(faithful)
    hits = grid.sum((1, 2))
    wall = total("wallMs")
    delta, ci = _differences(correct)
    passed = (
        hits[7] > 0
        and hits[4] >= hits[7] + 3
        and 100 * hits[4] * wall[7] >= 101 * hits[7] * wall[4]
        and ci[0, 0] > 0
    )
    unique = all(
        hits[4] > hits[i] and hits[4] * wall[i] > hits[i] * wall[4] and ci[j, 0] > 0
        for j, i in enumerate((0, 5, 6), start=1)
    )
    return {
        "hits": hits,
        "fidelity": follow.sum((1, 2)),
        "wallMs": wall,
        "tokens": total("tokens"),
        "goodput": 1000 * hits / wall,
        "byGroup": grid.sum(2),
        "fidelityByGroup": follow.sum(2),
        "byAgreement": grid.sum(1),
        "fidelityByAgreement": follow.sum(1),
        "byGroupAgreement": grid,
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": unique,
    }


def report():
    table, risk = assignments(notice.read(8853), data.read(8867))
    ep, lock = live.read(8861), live.read(8864)
    truth = live.labels()
    _check(ep["choice"], (64,), "choice", codes=2)
    _check(truth["source"], (64,), "source", codes=2)
    _check(truth["truth"], (64, 4, 2), "truth", codes=2)
    n = np.bincount(risk, minlength=2)
    matched = ep["choice"] == truth["source"]
    right = np.bincount(risk[matched], minlength=2)
    checks = {
        "groupN": n,
        "correctSources": right,
        "sourceRate": np.array(
            [k / size if size else -1.0 for k, size in zip(right, n, strict=True)]
        ),
        "quota": np.stack([(table[0] == k).sum(1) for k in range(4)], axis=-1).astype(
            float
        ),
    }
    rows = [
        replay(table, risk, ep, live.read(8862 + i), lock["pred"][i], truth)
        for i in range(2)
    ]
    checks.update({k: np.stack([r[k] for r in rows]) for k in rows[0]})
    score = data.read(8868)
    for key, expected in checks.items():
        eq(score[key].shape, expected.shape, err_msg=key)
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], expected, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            eq(score[key], expected, err_msg=key)
    return {
        "run": 8869,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8853, 8861, 8862, 8863, 8864, 8867, 8868)],
        "layout": "Exact first-order inclusion weights via 64 cyclic allocations. Paired family uncertainty intervals use the fixed original quota.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "passed": checks["passed"],
        "unique": checks["unique"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8869, "verify"), *report())
