"""R9512. Audit the trusted lookup with exact eight-response path masses."""

from fractions import Fraction
from itertools import product
from math import prod

import numpy as np

eq = np.testing.assert_array_equal


def last_rank(prefix, arm):
    """Rank of the final read, decided without seeing its result."""
    if arm == 0:
        return next((i for i, bit in enumerate(prefix) if bit), 7)
    return 0 if arm == 1 else 7


def path(bits, arm):
    """Return the path mass and 32 joint flip masses in units of 1/(2*32*1024**8)."""
    final = last_rank(bits[:7], arm)
    cached = bits if arm == 3 else bits[:7]
    total = 0
    changed = [0] * 32
    for q, err in ((1, 12), (12, 1)):
        local = []
        for rank in range(8):
            # Sum over the unobserved physical change and cache error.
            weights = [0, 0]
            for flip, mistake in product((0, 1), repeat=2):
                if rank < len(cached) and flip ^ mistake != cached[rank]:
                    continue
                if rank == final and arm != 3 and flip != bits[-1]:
                    continue
                weights[flip] += (q if flip else 32 - q) * (
                    err if mistake else 32 - err
                )
            local.append(weights)
        mass = prod(map(sum, local))
        total += mass
        for i, (a, b) in enumerate(local):
            changed[i] += mass // (a + b) * b
        # Unseen sites have the regime's change frequency. Carry the extra
        # factor of 32 throughout to avoid rounding when the mass is odd.
        for j in range(8, 32):
            changed[j] += mass * q
    return 32 * total, [32 * x for x in changed[:8]] + changed[8:]


def enumerate_paths():
    denominator = 2 * 32 * 1024**8
    values = []
    prob = np.empty((4, 256, 32))
    for arm in range(4):
        mass = correct = 0
        for k, bits in enumerate(product((0, 1), repeat=8)):
            weight, flip = path(bits, arm)
            mass += weight
            correct += sum(max(x, weight - x) for x in flip)
            prob[arm, k] = [x / weight for x in flip]
        if mass != denominator:
            raise AssertionError("Ordered transcript probabilities do not sum to one")
        values.append(Fraction(correct, denominator))
    return values, prob


def replay(bank, raw, table):
    order = bank["order"]
    n = len(order)
    shape = (n, 2, 4, 4)
    eq(np.sort(order), np.broadcast_to(np.arange(32), (n, 32)))
    eq(bank["cache"][:, 1, :, 0], bank["cache"][:, 1, :, 1])
    eq(bank["cache"][:, 1, 0, 0], bank["cache"][:, 1, 1, 0])
    for key in ("site", "ledger", "reply", "prob"):
        arr = raw[key]
        eq(arr.shape, (*shape, 32 if key == "prob" else 8))
        eq(arr[:, :, :2], arr[:, :, 2:])
    eq(raw["prob"].dtype, np.float64)
    ledger = np.zeros((4, 8), np.int8)
    ledger[:3, -1] = 1
    eq(raw["ledger"], np.broadcast_to(ledger, (*shape, 8)))
    expected = np.empty_like(raw["prob"])
    for h, twin, phase in np.ndindex(n, 2, 4):
        truth = bank["truth"][h, twin]
        current = bank["cache"][h, 1, twin, 0] if phase % 2 else truth
        old = bank["old"][h]
        first = order[h, :7]
        prefix = tuple(current[first] != old[first])
        for arm in range(4):
            idx = (h, twin, phase, arm)
            last = order[h, last_rank(prefix, arm)]
            sites = raw["site"][idx]
            if not np.array_equal(sites[:7], first) or sites[7] != last:
                raise AssertionError(("Invalid action", idx))
            reply = current[sites].copy()
            if arm < 3:
                reply[-1] = truth[last]
            if not np.array_equal(raw["reply"][idx], reply):
                raise AssertionError(("Invalid response", idx))
            code = int(np.packbits(reply != old[sites])[0])
            expected[idx][order[h]] = table[arm, code]
    np.testing.assert_allclose(
        raw["prob"], expected, rtol=0, atol=1e-14, equal_nan=False
    )
    eq(raw["prob"] > 0.5, expected > 0.5)


def scores(bank, raw, s, values):
    eq(s["exact"], list(map(str, values)))
    eq(s["theory"], list(map(float, values)))
    eq(s["theoryGain"], [float(values[0] - v) for v in values[1:]])
    old = bank["old"][:, None, None, None, :]
    truth = bank["truth"][:, :, None, None, :]
    hits = (np.where(raw["prob"] > 0.5, -old, old) == truth).sum(-1)
    eq(s["hits"], hits)
    eq(hits[:, :, :2], hits[:, :, 2:])
    eq(s["restored"], True)
    stale = hits[:, :, 1]
    eq(s["mean"], stale.mean((0, 1)))
    error = raw["prob"][:, :, 1] - (truth[:, :, 0] != old[:, :, 0])
    np.testing.assert_allclose(
        s["brier"], (error**2).mean((0, 1, 3)), rtol=0, atol=1e-12
    )
    n = len(hits)
    rng = np.random.default_rng(9501001)
    eq(
        raw["schedule"],
        np.stack([rng.permutation(4) for _ in range(n * 8)]).reshape(n, 2, 4, 4),
    )
    eq(raw["ns"].shape, (n, 2, 4, 4, 2))
    if raw["ns"].min() <= 0:
        raise AssertionError("Nonpositive measured times")
    for arm in range(4):
        wall, cpu = raw["ns"][:, :, 1, arm].reshape(-1, 2).T
        np.testing.assert_allclose(
            s["cost"][arm],
            np.array(
                [wall.mean(), np.median(wall), np.percentile(wall, 95), cpu.mean()]
            )
            / 1e3,
            rtol=1e-12,
            atol=1e-9,
        )
    draws = np.random.default_rng(951101).integers(n, size=(4096, n))
    passed = True
    for i, cut in enumerate((Fraction(1, 4), Fraction(1, 4), Fraction(1, 2))):
        diff = (stale[:, :, 0] - stale[:, :, 1 + i]).mean(1)
        ci = np.percentile(diff[draws].mean(1), [2.5, 97.5])
        eq(s["gain"][i], diff.mean())
        eq(s["ci"][i], ci)
        passed &= (
            values[0] - values[1 + i] >= cut and diff.mean() >= float(cut) and ci[0] > 0
        )
    eq(s["useful"], passed)


def report():
    import rtm_repair_memodayledger_data as m
    import rtm_repair_memodayscalelog_data as history
    from rtm_repair_memodaytwincache_data import generate

    bank, raw, s = map(m.read, range(9509, 9512))
    for key, a in generate(history.read(9329)["route"], 950901).items():
        eq(bank[key], a)
    signal = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(signal.sum((1, 3)) >= 32, 1, -1))
    values, table = enumerate_paths()
    replay(bank, raw, table)
    scores(bank, raw, s, values)
    return {
        "run": 9512,
        "registration": m.REG,
        "sources": [m.PINS[i] for i in (9329, 9509, 9510, 9511)],
        "layout": "Exact enumeration of 256 ordered reply strings per arm. Fresh history replay, action and lookup source before response, posterior by rank, restored outcomes, paired intervals and timing.",
    }, {
        "reproduced": np.asarray(True),
        "verifiedQueries": np.asarray(raw["site"].size),
        "pathsPerArm": np.asarray(table.shape[1]),
        "restored": s["restored"],
        "useful": s["useful"],
    }


if __name__ == "__main__":
    import rtm_repair_memodayledger_data as m

    m.io.save(m.file(9512, "verify"), *report())
