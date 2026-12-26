"""R9496. Rebuild the fixed timing sample and check all decisions and costs."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaytailcost_plan as m
import rtm_repair_memodaytailpair_data as pair

eq = np.testing.assert_array_equal


def check(raw, saved, index, truth, scores, lengths, tick, order):
    ref = np.empty((32, 5, 16))
    expected = np.empty((32, 16), bool)
    for site in range(32):
        twin, ctx = divmod(site, 16)
        for j, arm in enumerate((0, 2, 3, 6, 7)):
            ref[site, j] = scores[arm, tick[site], ctx]
        # Recover each fact from its bit within the four-report enumeration.
        side = 0 if truth[twin, site] == 1 else 1
        reports = index[4 * ctx : 4 * ctx + 4, :, side].ravel()
        expected[site] = (reports & np.repeat([2, 1], 8)) == 0

    same = (
        np.array_equal(raw["lengths"], np.tile(lengths, (2, 1)))
        and np.array_equal(raw["tick"], tick)
        and np.array_equal(raw["order"], order)
    )
    rates, correct, peaks = [], [], []
    for j in range(5):
        gpu = raw["scores"][:, j]
        delta = abs(gpu - ref[:, j]).max()
        changed = np.count_nonzero((gpu > 0) != (ref[:, j] > 0))
        eq(saved["scoreError"][j], delta)
        eq(saved["flips"][j], changed)
        same = same and delta <= 0.0001 and changed == 0
        hits = int(np.count_nonzero((gpu > 0) == expected))
        wall, cpu, peak = raw["ns"][:, j].T.tolist()
        if min(min(wall), min(cpu), min(peak), min(raw["base"][:, j])) <= 0:
            raise ValueError("Invalid sample")
        wall.sort()
        elapsed = sum(wall)
        rate = Fraction(hits * 10**9, elapsed)
        correct.append(hits)
        peaks.append(max(peak))
        rates.append(rate)
        eq(saved["hits"][j], hits)
        eq(saved["peakBytes"][j], max(peak))
        eq(
            saved["totalBytes"][j],
            max(int(raw["base"][i, j]) + p for i, p in enumerate(peak)),
        )
        # Linear interpolation at rank 0.95 * 31 = 29.45.
        for key, value in (
            ("wallMs", elapsed / 1e6),
            ("medianMs", (wall[15] + wall[16]) / 2e6),
            ("p95Ms", (11 * wall[29] + 9 * wall[30]) / 20e6),
            ("cpuMs", sum(cpu) / 1e6),
            ("rate", float(rate)),
        ):
            np.testing.assert_allclose(saved[key][j], value, rtol=1e-12, atol=1e-12)
    eq(saved["valid"], same)
    wins = [
        same
        and rates[0] >= Fraction(11, 10) * rates[j]
        and peaks[0] <= peaks[j]
        and correct[0] >= correct[j]
        for j in range(1, 5)
    ]
    eq(saved["wins"], wins)
    eq(saved["efficient"], all(wins))


def report():
    index = pair.read(9482)["index"]
    bank = pair.read(9483)
    ticks = pair.read(9490)["tick"]
    scores = pair.read(9489)["scores"]
    plan = m.read(9492)
    saved = m.read(9495)
    rng = np.random.default_rng(949201)
    order = np.stack([rng.permutation(5) for _ in range(32)])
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
            m.read(9493 + i),
            {k: v[i] for k, v in saved.items()},
            index,
            bank["truth"][0],
            scores[i],
            pair.read(9487 + i)["lengths"],
            tick,
            order,
        )
    return {
        "run": 9496,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (9482, 9483, 9487, 9488, 9489, 9490, 9492, 9493, 9494, 9495)
        ],
        "layout": "Checked DP weights and randomized order, both report bits, every timing and score, and all four resource comparisons per backbone.",
    }, {
        "reproduced": np.asarray(True),
        "valid": saved["valid"],
        "efficient": saved["efficient"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9496, "verify"), *report())
