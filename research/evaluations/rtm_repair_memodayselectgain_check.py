"""R9597. Rebuild the timed sample and independently verify cache and efficiency ratios."""

from fractions import Fraction

import numpy as np
from rtm_repair_memodayboost_check import schedule as hard_schedule

eq = np.testing.assert_array_equal


def schedule(old, prob):
    tick, _ = hard_schedule(old, prob)
    rng = np.random.default_rng(958701)
    return tick, np.stack([rng.permutation(12) for _ in range(32)])


def check(raw, saved, index, truth, scores, tick, order, hooks, superior):
    eq(scores.shape, (26, 3, 16, 16))
    eq(raw["scores"].shape, (32, 12, 16))
    eq(raw["scores"].dtype, np.float32)
    eq(raw["ns"].shape, (32, 12, 3))
    eq(raw["base"].shape, (32, 12))
    eq(raw["lengths"].shape, (16, 2))
    if (
        not np.isfinite(raw["scores"]).all()
        or not np.isfinite(scores).all()
        or not np.isin(tick, (0, 4, 8)).all()
    ):
        raise ValueError("Invalid scores or trust tick")
    valid = (
        hooks
        and np.array_equal(raw["timedLengths"], np.tile(raw["lengths"], (2, 1)))
        and np.array_equal(raw["tick"], tick)
        and np.array_equal(raw["order"], order)
    )
    expected = np.empty((32, 16), bool)
    for site in range(32):
        twin, ctx = divmod(site, 16)
        side = int(truth[twin, site] < 0)
        reports = index[4 * ctx : 4 * ctx + 4, :, side].ravel()
        expected[site] = (reports & np.repeat([2, 1], 8)) == 0

    rates, peaks, elapsed = [], [], []
    # The two cached paths must make exactly the choices of the uncached rules.
    for j, arm in enumerate((0, 1, 12, 3, 4, 5, 6, 7, 0, 4, 10, 14)):
        ref = np.stack(
            [scores[arm, k // 4, site % 16] for site, k in enumerate(tick)]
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
        elapsed.append(sum(wall))
        rates.append(Fraction(hits * 10**9, elapsed[j]))
        peaks.append(max(peak))
        eq(saved["peakBytes"][j], peaks[j])
        eq(saved["totalBytes"][j], max(a + b for a, b in zip(base, peak, strict=True)))
        for k, x in (
            ("wallMs", elapsed[j] / 1e6),
            ("cpuMs", sum(cpu) / 1e6),
            ("medianMs", (wall[15] + wall[16]) / 2e6),
            ("p95Ms", (11 * wall[29] + 9 * wall[30]) / 20e6),
            ("rate", float(rates[j])),
        ):
            np.testing.assert_allclose(saved[k][j], x, rtol=1e-12, atol=1e-12)
    eq(saved["valid"], valid)
    wins = [
        valid and rates[0] >= Fraction(11, 10) * rates[j] and peaks[0] <= peaks[j]
        for j in (3, 4, 5, 6, 7, 11)
    ]
    eq(saved["wins"], wins)
    eq(saved["efficient"], superior and all(wins))
    eq(saved["cacheSpeedup"], [elapsed[0] / elapsed[8], elapsed[4] / elapsed[9]])


def report():
    import rtm_repair_memodayselectgain_data as m

    index, bank = m.read(9586)["index"], m.read(9587)
    tick, order = schedule(bank["old"][0], bank["prob"][0, 0, :, 1, 4])
    scores, gates, saved = m.read(9593)["scores"], m.read(9595), m.read(9596)
    for i in range(2):
        check(
            m.read(9591 + i),
            {k: v[i] for k, v in saved.items()},
            index,
            bank["truth"][0],
            scores[i],
            tick,
            order,
            gates["hooks"][i],
            gates["superior"][i],
        )
    return {
        "run": 9597,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9586, 9587, 9591, 9592, 9593, 9595, 9596)],
        "layout": "Reconstructed first independent DP history, report labels, timing order, twelve path metrics, two cache speedups and six exact throughput comparisons.",
    }, {
        "reproduced": np.asarray(True),
        "valid": saved["valid"],
        "efficient": saved["efficient"],
        "efficientBoth": saved["efficient"].all(),
        "cacheSpeedup": saved["cacheSpeedup"],
    }


if __name__ == "__main__":
    import rtm_repair_memodayselectgain_data as m

    m.io.save(m.file(9597, "check"), *report())
