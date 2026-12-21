"""R7221. Rebuild each calibration budget with exact masses and count terminal edits."""

import numpy as np
import rtm_repair_pricecal_score as score
from rtm_repair_gainpair_counts import rates, usage
from rtm_repair_gainpair_verify import DIRECT, compare, pool
from rtm_repair_pricecal_check import calibrate
from rtm_repair_stopaudit_check import rebuild

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7221, "verify")


def budget_bound(fixed, total):
    """Lower envelope through the three distinct expense levels."""
    zero, one, two = fixed[0], fixed[1], min(fixed[2:])
    if total >= 32:
        return min(zero, one, two)
    if total < 16:
        return zero + total / 16 * min(0, one - zero, (two - zero) / 2)
    return min(
        zero,
        one,
        zero + (two - zero) * total / 32,
        one + (two - one) * (total - 16) / 16,
    )


def audit(index, bank, q, frozen, fixed, passed):
    mass, estimate = calibrate()
    compare(
        {k: frozen[k] for k in ("mass", "estimate")},
        {"mass": mass, "estimate": estimate},
    )
    spend = []
    error = []
    means = []
    for row, c in enumerate(estimate):
        num, state = (x[..., 1, :] for x in rebuild(q, c))
        if not np.array_equal(num, frozen["calls"][row]) or not np.array_equal(
            state, frozen["state"][row]
        ):
            raise ValueError("Different inspection paths")
        law = np.repeat(mass[None, row], 5, axis=0)
        use = usage(num, law)
        spend.append(16 * (use[..., 1] + 2 * use[..., 2]))
        bad = usage(np.array([0, 2, 1, 1])[state], law)
        error.append(0.5 * bad[..., 1] + bad[..., 2])
        means.append(pool(rates(index, bank, state, law)[:, 0].mean(1)))
    costs = np.stack(spend)
    wrong = np.stack(error)
    total = costs[:, 0].mean(1) + np.array([0, 2, 4, 8, 16, 32])
    control = np.array([budget_bound(fixed, n) for n in total])
    main = wrong[:, 0].mean(1)
    all_rates = np.stack(means)
    full = all_rates[:, 0]
    effect = full[0, :, 46] - full[-1, :, 46]
    gates = np.array(
        [
            4 * total[0] <= 3 * total[-1] + 4e-12,
            main[0] - main[-1] <= 0.005 + 1e-12,
            main[0] + 0.01 <= control[0] + 1e-12,
        ]
    )
    ok = all(gates) and min(effect) >= -0.005 - 1e-12 and all(passed)
    delta = all_rates[0, ..., 46] - all_rates[0][..., DIRECT].max(-1)
    both = ok and min(delta[0]) >= 0.01 - 1e-12 and delta[1:].min() > 1e-12
    return {
        "target": costs,
        "wrong": wrong,
        "total": total,
        "baseline": control,
        "mean": full,
        "preserve": effect,
        "gates": gates,
        "saved": np.asarray(ok),
        "delta": delta,
        "both": np.asarray(both),
    }


def report():
    frozen = io.load(p.DEST, PINS[7219])
    result = io.load(score.DEST, PINS[7220])
    q = io.load(p.stop.src.DEST, PINS[7207])["q"]
    grid = io.load(score.base.p.DEST, PINS[7213])["grid"]
    index = io.load(score.base.src.DEST, PINS[7201])["index"]
    bank = io.load(score.base.panel.DEST, PINS[7204])["bank"]
    passed = io.load(score.base.src.file(7206, "verify"), PINS[7206])["passed"]
    fixed = io.load(p.stop.src.file(7208, "score"), PINS[7208])["wrong"][0].mean(0)[:5]
    compare(
        result,
        audit(index, np.concatenate([bank, grid], axis=2), q, frozen, fixed, passed),
    )
    return {
        "run": 7221,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7201, 7204, 7206, 7207, 7208, 7213, 7219, 7220)],
        "layout": "Exact calibration probabilities, independent decisions for all possible counts, integer frequency reconstruction and the three-cost lower envelope.",
    }, {
        "matched": np.array([frozen["state"].size, frozen["mass"].size]),
        "saved": result["saved"],
        "both": result["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
