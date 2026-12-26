"""R9527. Rebuild the fixed timing sample and verify the two resource gates."""

from fractions import Fraction

import numpy as np

eq = np.testing.assert_array_equal


def check(raw, saved, index, truth, scores, tick, order, hooks, maintained, superior):
    ref = np.empty((32, 7, 16))
    expected = np.empty((32, 16), bool)
    for site in range(32):
        twin, ctx = divmod(site, 16)
        ref[site] = scores[:7, tick[site], ctx]
        # The query switches from the high to the low fact bit halfway through.
        side = 0 if truth[twin, site] == 1 else 1
        reports = index[4 * ctx : 4 * ctx + 4, :, side].ravel()
        expected[site] = (reports & np.repeat([2, 1], 8)) == 0

    valid = (
        hooks
        and np.array_equal(raw["timedLengths"], np.tile(raw["lengths"], (2, 1)))
        and np.array_equal(raw["tick"], tick)
        and np.array_equal(raw["order"], order)
    )
    rates, peaks, times = [], [], []
    for j in range(7):
        gpu = raw["scores"][:, j]
        delta = abs(gpu - ref[:, j]).max()
        changed = np.count_nonzero((gpu > 0) != (ref[:, j] > 0))
        eq(saved["scoreError"][j], delta)
        eq(saved["flips"][j], changed)
        valid = valid and delta <= 0.0001 and changed == 0
        hits = int(np.count_nonzero((gpu > 0) == expected))
        wall, cpu, peak = raw["ns"][:, j].T.tolist()
        if min(min(wall), min(cpu), min(peak), min(raw["base"][:, j])) <= 0:
            raise ValueError("Invalid sample")
        wall.sort()
        elapsed = sum(wall)
        rate = Fraction(hits * 10**9, elapsed)
        times.append(elapsed)
        peaks.append(max(peak))
        rates.append(rate)
        eq(saved["hits"][j], hits)
        eq(saved["peakBytes"][j], max(peak))
        eq(
            saved["totalBytes"][j],
            max(int(raw["base"][i, j]) + p for i, p in enumerate(peak)),
        )
        # Rank 0.95 * 31 = 29.45 in zero-based indexing.
        for key, value in (
            ("wallMs", elapsed / 1e6),
            ("medianMs", (wall[15] + wall[16]) / 2e6),
            ("p95Ms", (11 * wall[29] + 9 * wall[30]) / 20e6),
            ("cpuMs", sum(cpu) / 1e6),
            ("rate", float(rate)),
        ):
            np.testing.assert_allclose(saved[key][j], value, rtol=1e-12, atol=1e-12)
    eq(saved["valid"], valid)
    eq(
        saved["kept"],
        valid
        and maintained
        and peaks[0] <= peaks[1]
        and Fraction(times[0], times[1]) <= Fraction(3, 4),
    )
    wins = [
        valid and rates[0] >= Fraction(11, 10) * rates[j] and peaks[0] <= peaks[j]
        for j in range(3, 7)
    ]
    eq(saved["wins"], wins)
    eq(saved["efficient"], superior and all(wins))


def report():
    import rtm_repair_memodayearlygate_data as m

    index = m.read(9518)["index"]
    bank = m.read(9519)
    plan = m.read(9520)
    scores = m.read(9523)["scores"]
    ticks = m.read(9524)["tick"]
    gates = m.read(9525)
    saved = m.read(9526)
    rng = np.random.default_rng(952001)
    order = np.stack([rng.permutation(7) for _ in range(32)])
    tick = np.empty(32, np.uint8)
    for site in range(32):
        twin = site // 16
        flip = bank["prob"][0, 0, twin, 1, 4, site]
        tick[site] = round(8 * (flip if bank["old"][0, site] < 0 else 1 - flip))
        eq(tick[site], ticks[0, 0, 0, twin, 1, site])
    eq(plan["tick"], tick)
    eq(plan["order"], order)
    for i in range(2):
        check(
            m.read(9521 + i),
            {k: v[i] for k, v in saved.items()},
            index,
            bank["truth"][0],
            scores[i],
            tick,
            order,
            gates["hooks"][i],
            gates["maintained"][i],
            gates["superior"][i],
        )
    return {
        "run": 9527,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in range(9518, 9527)],
        "layout": "Checked independent DP schedule, both report bits, scores, timing, paired allocation peaks, retention vs terminal and four direct comparisons.",
    }, {
        "reproduced": np.asarray(True),
        "valid": saved["valid"],
        "kept": saved["kept"],
        "efficient": saved["efficient"],
        "keepBoth": saved["kept"].all(),
        "efficientBoth": saved["efficient"].all(),
    }


if __name__ == "__main__":
    import rtm_repair_memodayearlygate_data as m

    m.io.save(m.file(9527, "check"), *report())
