"""R9666. Verify the timing schedule and exact throughput thresholds."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaytrustscale_data as m

eq = np.testing.assert_array_equal


def check(raw, saved, index, truth, scores, plan, hooks, superior):
    tick, cause, order = plan
    eq(index.shape, (64, 4, 2))
    eq(truth.shape, (2, 32))
    eq(scores.shape, (7, 3, 9, 16, 16))
    for name, shape, dtype in (
        ("scores", (32, 7, 16), np.float32),
        ("ns", (32, 7, 3), np.int64),
        ("base", (32, 7), np.int64),
        ("tick", (32,), np.uint8),
        ("cause", (32,), np.uint8),
    ):
        eq(raw[name].shape, shape)
        eq(raw[name].dtype, dtype)
    eq(raw["lengths"][0].shape, (16, 2))
    eq(raw["timedLengths"].shape, (32, 2))
    eq(raw["order"].shape, (32, 7))
    if (
        not np.isfinite(raw["scores"]).all()
        or not np.isfinite(scores).all()
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin(index, (0, 1, 2, 3)).all()
        or not np.isin(tick, range(9)).all()
        or not np.isin(cause, range(3)).all()
        or any(
            raw[k].dtype.kind not in "iu" for k in ("lengths", "timedLengths", "order")
        )
        or not all(0 < actual <= padded for actual, padded in raw["lengths"][0])
    ):
        raise ValueError("Invalid score, source, cause or token count")
    valid = (
        hooks
        and np.array_equal(raw["timedLengths"], np.tile(raw["lengths"][0], (2, 1)))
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

    paths = tuple(range(7))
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
        for j in (1, 2, 3, 4, 5)
    ]
    eq(saved["wins"], wins)
    eq(saved["efficient"], superior and all(wins))


def report():
    index = m.prev.read(9648)["index"]
    truth = m.prev.read(9649)["truth"][0]
    seal, gates, saved = map(m.read, (9662, 9664, 9665))
    q = seal["indices"][0, 0, 1]
    route = np.asarray([q[j // 16, 1, j] for j in range(32)])
    rng = np.random.default_rng(966501)
    plan = (route % 9, route // 9, np.stack([rng.permutation(7) for _ in range(32)]))
    for i in range(2):
        check(
            m.read(9660 + i),
            {k: v[i] for k, v in saved.items()},
            index,
            truth,
            seal["scores"][0, i],
            plan,
            gates["hooks"][0, i],
            gates["internal"][0, i],
        )
    return m.meta(
        9666,
        [9648, 9649, 9660, 9661, 9662, 9664, 9665],
        "Derived schedule and labels, allocation and latency checks and five exact throughput comparisons.",
    ), {
        "reproduced": np.asarray(True),
        "valid": saved["valid"],
        "efficient": saved["efficient"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9666, "check"), *report())
