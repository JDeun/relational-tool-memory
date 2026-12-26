"""R9635. Independently verify the split writer and ten timed controls."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaycausesplit_data as m
import rtm_repair_memodaycausewrite_data as prev

eq = np.testing.assert_array_equal


def schedule(ticks, cause):
    sites = [(0, 0, j // 16, 1, j) for j in range(32)]
    selected = [np.array([x[s] for s in sites]) for x in (ticks, cause)]
    rng = np.random.default_rng(963401)
    return selected[0], selected[1], np.stack([rng.permutation(11) for _ in range(32)])


def check(raw, saved, index, truth, scores, plan, hooks, superior):
    tick, cause, order = plan
    eq(index.shape, (64, 4, 2))
    eq(truth.shape, (2, 32))
    eq(scores.shape, (24, 3, 3, 16, 16))
    for name, shape, dtype in (
        ("scores", (32, 11, 16), np.float32),
        ("ns", (32, 11, 3), np.int64),
        ("base", (32, 11), np.int64),
        ("tick", (32,), np.uint8),
        ("cause", (32,), np.uint8),
    ):
        eq(raw[name].shape, shape)
        eq(raw[name].dtype, dtype)
    eq(raw["lengths"].shape, (16, 2))
    eq(raw["timedLengths"].shape, (32, 2))
    eq(raw["order"].shape, (32, 11))
    if (
        not np.isfinite(raw["scores"]).all()
        or not np.isfinite(scores).all()
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin(index, (0, 1, 2, 3)).all()
        or not np.isin([tick, cause], (0, 1, 2)).all()
        or any(
            raw[k].dtype.kind not in "iu" for k in ("lengths", "timedLengths", "order")
        )
        or not all(0 < actual <= padded for actual, padded in raw["lengths"])
    ):
        raise ValueError("Invalid score, source, cause or token count")
    valid = (
        hooks
        and np.array_equal(raw["timedLengths"], np.tile(raw["lengths"], (2, 1)))
        and np.array_equal(raw["tick"], tick)
        and np.array_equal(raw["cause"], cause)
        and np.array_equal(raw["order"], order)
    )
    expected = np.empty((32, 16), bool)
    for site in range(32):
        twin, ctx = divmod(site, 16)
        side = int(truth[twin, site] < 0)
        reports = index[4 * ctx : 4 * ctx + 4, :, side].ravel()
        expected[site] = (reports & np.repeat([2, 1], 8)) == 0

    paths = (0, 1, 3, 4, 5, 6, 7, 8, 9, 20, 21)
    eq(m.TIMED, paths)
    rates, peaks = [], []
    for j, arm in enumerate(paths):
        ref = np.stack(
            [scores[arm, cause[s], tick[s], s % 16] for s in range(32)]
        ).astype(float)
        actual = raw["scores"][:, j]
        error = np.max(np.abs(actual - ref))
        flips = np.count_nonzero((actual > 0) != (ref > 0))
        hits = int(np.count_nonzero((actual > 0) == expected))
        valid = valid and error <= 1e-4 and flips == 0
        eq(saved["hits"][j], hits)
        eq(saved["scoreError"][j], error)
        eq(saved["flips"][j], flips)
        wall, cpu, peak = raw["ns"][:, j].T.tolist()
        base = raw["base"][:, j].tolist()
        if min(min(wall), min(cpu), min(peak), min(base)) <= 0:
            raise ValueError("Timing and allocation must be positive")
        wall.sort()
        rates.append(Fraction(hits * 10**9, sum(wall)))
        peaks.append(max(peak))
        eq(saved["peakBytes"][j], peaks[j])
        eq(saved["totalBytes"][j], max(a + b for a, b in zip(base, peak, strict=True)))
        for key, value in (
            ("wallMs", sum(wall) / 1e6),
            ("cpuMs", sum(cpu) / 1e6),
            ("medianMs", (wall[15] + wall[16]) / 2e6),
            ("p95Ms", (11 * wall[29] + 9 * wall[30]) / 20e6),
            ("rate", float(rates[j])),
        ):
            np.testing.assert_allclose(saved[key][j], value, rtol=1e-12, atol=1e-12)
    eq(saved["valid"], valid)
    wins = [
        valid and rates[0] >= Fraction(11, 10) * rates[j] and peaks[0] <= peaks[j]
        for j in (2, 3, 4, 5, 6, 9, 10)
    ]
    eq(saved["wins"], wins)
    eq(saved["efficient"], superior and all(wins))


def report():
    index = prev.read(9617)["index"]
    truth = prev.read(9618)["truth"][0]
    policy, gates, saved = m.read(9631), m.read(9633), m.read(9634)
    routes = prev.read(9624)
    plan = schedule(routes["ticks"], routes["cause"])
    for i in range(2):
        check(
            m.read(9629 + i),
            {k: v[i] for k, v in saved.items()},
            index,
            truth,
            policy["scores"][i],
            plan,
            gates["hooks"][i],
            gates["superior"][i],
        )
    return {
        "run": 9635,
        "registration": m.REG,
        "sources": [
            m.PINS[k] for k in (9617, 9618, 9624, 9629, 9630, 9631, 9633, 9634)
        ],
        "layout": "Independent reconstruction of both sampled causes and source directions, schedule, report bits, prediction signs, timing quantiles, peak allocations and seven exact throughput gates.",
    }, {
        "reproduced": np.asarray(True),
        "valid": saved["valid"],
        "efficient": saved["efficient"],
        "efficientBoth": saved["efficient"].all(),
    }


if __name__ == "__main__":
    m.io.save(m.file(9635, "check"), *report())
