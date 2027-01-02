"""R9505. Integer excess reward, ordered query replay and paired outcomes."""

from fractions import Fraction
from math import comb

import numpy as np
import rtm_repair_memodayknown_theory as m

eq = np.testing.assert_array_equal


def evidence(c, e):
    """Unnormalized regime likelihoods of ordered reference replies."""
    return 20 ** (c - e) * 12**e, 31 ** (c - e)


def posterior(c, e):
    a, b = evidence(c, e)
    # Target agreement and conflict masses are 632 and 392 out of 1024
    # under either regime. Only references alter the relative regime odds.
    return (
        (a + 12 * b) / (32 * (a + b)),
        12 / 632,
        (20 * a + 372 * b) / (392 * (a + b)),
    )


def optimum():
    """Maximize excess correct over always keeping history, without conditional DP."""
    gain, action = {}, {}
    for spent in range(8, -1, -1):
        for t in range(spent + 1):
            c = spent - t
            for e in range(c + 1):
                a, b = evidence(c, e)
                for d in range(t + 1):
                    state = t, d, c, e
                    if spent == 8:
                        # Only a conflict can change the preferred direction. Its
                        # flip mass minus persistence mass is +/-352. One reference
                        # needs a factor 32 to share the 1024 denominator.
                        gain[state] = 0
                        if d:
                            gain[state] = (
                                d
                                * 352
                                * max(0, b - a)
                                * 32**c
                                * 392 ** (d - 1)
                                * 632 ** (t - d)
                            )
                    else:
                        target = gain[t + 1, d, c, e] + gain[t + 1, d + 1, c, e]
                        reference = gain[t, d, c + 1, e] + gain[t, d, c + 1, e + 1]
                        action[state] = reference > target
                        gain[state] = max(target, reference)
    base = Fraction(51, 2)
    values = []
    for c in range(9):
        # Fixed counts allow marginalizing all targets by their expected
        # number of conflicts. Sum the positive reference likelihood gap.
        mass = 0
        for e in range(c + 1):
            a, b = evidence(c, e)
            mass += comb(c, e) * max(0, b - a)
        values.append(base + Fraction((8 - c) * 352 * mass, 2 * 1024 * 32**c))
    values.append(base + Fraction(gain[0, 0, 0, 0], 2 * 1024**8))
    return values, action


def replay(bank, raw, action, k):
    """Reconstruct each action using only its prefix, then reveal the next reply."""
    count = len(bank["old"])
    shape = (count, 3, 2, 4, 3)
    rows = bank["order"]
    eq(np.sort(rows), np.broadcast_to(np.arange(32), (count, 32)))
    for field, dims in (
        ("old", (32,)),
        ("truth", (2, 32)),
        ("target", (2, 32)),
        ("reference", (3, 2, 8)),
    ):
        eq(bank[field].shape, (count, *dims))
        if not np.isin(bank[field], (-1, 1)).all():
            raise ValueError("Invalid source sign")
    eq(bank["target"][:, 0], bank["target"][:, 1])
    eq(bank["target"][:, 0], bank["old"] * bank["truth"][:, 0] * bank["truth"][:, 1])
    for key in ("site", "reply", "prob"):
        eq(raw[key].shape, shape + ((32,) if key == "prob" else (8,)))
        eq(raw[key][:, :, :, :2], raw[key][:, :, :, 2:])
    eq(raw["prob"].dtype, np.float64)
    expected = np.empty_like(raw["prob"])
    for idx in np.ndindex(shape):
        h, scenario, twin, phase, policy = idx
        old = bank["old"][h]
        t = d = c = e = 0
        classes = [0] * 32
        for j in range(8):
            take = action[t, d, c, e] if policy == 0 else policy == 1 and j < k
            site = 32 + c if take else rows[h, t]
            if raw["site"][idx][j] != site:
                raise AssertionError(("Unexpected query", idx, j, site))
            if take:
                reply = bank["reference"][h, scenario, twin, c] if phase % 2 else 1
                e += int(reply == -1)
                c += 1
            else:
                reply = bank["target" if phase % 2 else "truth"][h, twin, site]
                bit = int(reply != old[site])
                classes[site] = 1 + bit
                d += bit
                t += 1
            if raw["reply"][idx][j] != reply:
                raise AssertionError(("Unexpected reply", idx, j, reply))
        expected[idx] = np.asarray(posterior(c, e))[classes]
    eq(raw["prob"], expected)


def scores(bank, raw, s, values, k):
    old = bank["old"][:, None, None, None, None]
    truth = bank["truth"][:, None, :, None, None]
    forecast = np.where(raw["prob"] > 0.5, -old, old)
    hits = (forecast == truth).sum(-1)
    eq(s["hits"], hits)
    eq(hits[:, :, :, :2], hits[:, :, :, 2:])
    eq(s["restored"], True)
    stale = hits[:, :, :, 1]
    eq(s["mean"], stale.mean((0, 2)))
    eq(s["refs"], (raw["site"][:, :, :, 1] >= 32).sum(-1).mean((0, 2)))
    error = raw["prob"] - (truth != old)
    np.testing.assert_allclose(
        s["brier"], np.square(error[:, :, :, 1]).mean((0, 2, 4)), rtol=0, atol=1e-12
    )
    for scenario, policy in np.ndindex(3, 3):
        wall, cpu = raw["ns"][:, scenario, :, 1, policy].reshape(-1, 2).T
        np.testing.assert_allclose(
            s["cost"][scenario, policy],
            np.asarray(
                [wall.mean(), np.median(wall), np.percentile(wall, 95), cpu.mean()]
            )
            / 1e3,
            rtol=1e-12,
            atol=1e-9,
        )
    ids = np.random.default_rng(950401).integers(len(hits), size=(4096, len(hits)))
    for scenario, arm in np.ndindex(3, 2):
        diff = (stale[:, scenario, :, 0] - stale[:, scenario, :, arm + 1]).mean(1)
        eq(s["gain"][scenario, arm], diff.mean())
        eq(s["ci"][scenario, arm], np.percentile(diff[ids].mean(1), [2.5, 97.5]))
    for j, comparator, cut, name in (
        (0, k, Fraction(1, 100), "adaptive"),
        (1, 0, Fraction(1, 2), "useful"),
    ):
        diff = values[-1] - values[comparator]
        np.testing.assert_allclose(s["theoryGain"][j], float(diff), rtol=0, atol=1e-14)
        eq(
            s[name],
            diff >= cut and s["gain"][0, j] >= float(cut) and s["ci"][0, j, 0] > 0,
        )
    eq(s["robust"], s["useful"] and min(s["gain"][1:, 1]) >= -0.1)


def inputs(bank, raw):
    keys = bank["keys"]
    route = bank["route"]
    eq(np.sort(keys), np.broadcast_to(np.sort(route), keys.shape))
    signal = (keys == route[:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(signal.sum((1, 3)) >= 32, 1, -1))
    gen = np.random.default_rng(np.random.SeedSequence(950201).spawn(2)[1])
    draw = gen.integers(64, size=(512, 2, 8), dtype=np.int16)
    eq(bank["draw"], draw)
    for twin, error in enumerate((12, 1)):
        for scenario, limit in enumerate((2 * error, 13, 26 - 2 * error)):
            eq(
                bank["reference"][:, scenario, twin],
                np.where(draw[:, twin] >= limit, 1, -1),
            )
    rng = np.random.default_rng(950301)
    schedule = np.stack([rng.permutation(3) for _ in range(512 * 3 * 2 * 4)])
    eq(raw["schedule"], schedule.reshape(512, 3, 2, 4, 3))
    eq(raw["ns"].shape, (512, 3, 2, 4, 3, 2))
    if min(raw["ns"].min(), raw["build"], raw["pages"].min()) <= 0:
        raise ValueError("Invalid SQL costs")


def report():
    theory, bank, raw, s = map(m.read, range(9501, 9505))
    values, actions = optimum()
    k = max(range(9), key=values.__getitem__)
    eq(theory["best"], k)
    eq(theory["values"], np.asarray(values, float))
    eq(theory["exact"], np.asarray([str(x) for x in values]))
    inputs(bank, raw)
    replay(bank, raw, actions, k)
    scores(bank, raw, s, values, k)
    return {
        "run": 9505,
        "registration": m.REG,
        "sources": [m.PINS[i] for i in range(9501, 9505)],
        "layout": "Integer excess rewards and fixed-count sums, reference inputs, pre-reply action replay, posterior, stale outcomes and paired intervals. Robustness only to the two registered reference shifts.",
    }, {
        "reproduced": np.asarray(True),
        "verifiedQueries": np.asarray(raw["site"].size),
        **{key: s[key] for key in ("restored", "useful", "adaptive", "robust")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9505, "verify"), *report())
