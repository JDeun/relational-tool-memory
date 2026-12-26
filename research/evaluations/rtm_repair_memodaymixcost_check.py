"""R9607. Independently audit graded timing, live levels and throughput."""

from fractions import Fraction

import numpy as np
from rtm_repair_memodayboost_check import schedule as hard_schedule

eq = np.testing.assert_array_equal


def schedule(old, prob):
    tick, _ = hard_schedule(old, prob)
    rng = np.random.default_rng(960401)
    return tick, np.stack([rng.permutation(7) for _ in range(32)])


def check(raw, saved, index, truth, policy, lengths, tick, order, hooks, superior):
    scores = policy["scores"]
    eq(scores.shape, (26, 3, 16, 16))
    eq(policy["prob"].shape, (16, 16))
    eq(policy["level"].shape, (16, 16))
    eq(lengths.shape, (16, 2))
    for name, shape, dtype in (
        ("scores", (32, 7, 16), np.float32),
        ("ns", (32, 7, 3), np.int64),
        ("base", (32, 7), np.int64),
        ("lengths", (32, 2), np.int64),
        ("level", (32, 3, 16), np.int64),
        ("prob", (32, 3, 16), np.float64),
    ):
        eq(raw[name].shape, shape)
        eq(raw[name].dtype, dtype)
    if (
        not np.isfinite(raw["scores"]).all()
        or not np.isfinite(scores).all()
        or not np.isin(tick, (0, 4, 8)).all()
        or not np.isin(policy["level"], (0, 1, 2)).all()
        or not all(((p >= 0) & (p <= 1)).all() for p in (raw["prob"], policy["prob"]))
        or lengths.dtype.kind not in "iu"
        or not ((0 < lengths[:, 0]) & (lengths[:, 0] <= lengths[:, 1])).all()
        or raw["tick"].dtype.kind not in "iu"
        or raw["order"].dtype.kind not in "iu"
    ):
        raise ValueError("Invalid timing inputs or grade grid")
    valid = (
        hooks
        and np.array_equal(raw["lengths"], np.tile(lengths, (2, 1)))
        and np.array_equal(raw["tick"], tick)
        and np.array_equal(raw["order"], order)
    )
    expected = np.empty((32, 16), bool)
    for site in range(32):
        twin, ctx = divmod(site, 16)
        side = int(truth[twin, site] < 0)
        reports = index[4 * ctx : 4 * ctx + 4, :, side].ravel()
        expected[site] = (reports & np.repeat([2, 1], 8)) == 0
        for j in range(3):
            valid = (
                valid
                and np.array_equal(raw["level"][site, j], policy["level"][ctx])
                and np.allclose(
                    raw["prob"][site, j], policy["prob"][ctx], atol=1e-9, rtol=0
                )
            )

    rates, peaks, elapsed = [], [], []
    for j, arm in enumerate((0, 3, 4, 1, 13, 14, 25)):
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
        for j in (1, 2, 4, 5)
    ]
    eq(saved["wins"], wins)
    eq(saved["efficient"], superior and all(wins))
    eq(saved["speedup"], elapsed[6] / elapsed[0])


def report():
    import rtm_repair_memodaymixcost_data as m
    import rtm_repair_memodaymixgain_fit as prior
    import rtm_repair_memodayselectgain_data as panel

    index, bank = panel.read(9586)["index"], panel.read(9587)
    tick, order = schedule(bank["old"][0], bank["prob"][0, 0, :, 1, 4])
    policy, gates, saved = prior.read(9599), prior.read(9601), m.read(9606)
    hooks = panel.read(9595)["hooks"]
    for i in range(2):
        check(
            m.read(9604 + i),
            {k: v[i] for k, v in saved.items()},
            index,
            bank["truth"][0],
            {k: v[i] for k, v in policy.items()},
            panel.read(9591 + i)["lengths"],
            tick,
            order,
            hooks[i] and gates["reproduced"],
            gates["superior"][i],
        )
    return {
        "run": 9607,
        "registration": m.REG,
        "sources": [
            m.PINS[k]
            for k in (9586, 9587, 9591, 9592, 9595, 9599, 9601, 9604, 9605, 9606)
        ],
        "layout": "Rebuilt stale DP proposals, seeded order, both report bits, grade probabilities and levels, seven measured arms, four exact efficiency comparisons and contrast speedup.",
    }, {
        "reproduced": np.asarray(True),
        "valid": saved["valid"],
        "efficient": saved["efficient"],
        "efficientBoth": saved["efficient"].all(),
        "speedup": saved["speedup"],
    }


if __name__ == "__main__":
    import rtm_repair_memodaymixcost_data as m

    m.io.save(m.file(9607, "check"), *report())
