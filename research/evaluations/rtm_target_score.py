"""R5997. Compare which experiences to distrust against the same number chosen at random."""

import numpy as np
import rtm_clause_outcome as task
import rtm_target_plan as plan
import rtm_target_random as rand

d = plan.d
DEST = d.file(5997, "target-score")
DENOM = 4**3 * 100**2


def trial(v, b):
    undo = np.argsort(plan.mix())
    choice = np.take(v["decisions"][:, b], undo, axis=3)
    agree = v["agree"][:, b, undo].reshape(2, 24, 4)
    if not np.all(agree == agree[:, :, :1]):
        raise ValueError("Order-dependent disagreement")
    obs = task.execute(choice)
    mass = task.weights(d.policy.Q)
    status = obs["status"]
    charge = d.policy.p.COST[status] / 100 + (choice[..., 0, None] != 0) * 0.06
    pair = task.means(charge, mass)
    rates = np.stack(
        [task.means((status == k).astype(float), mass) for k in range(4)], -1
    )
    axes = np.take(v["axes"][:, b], undo, axis=2)
    directions = axes.prod(-1) * np.tile([1, -1, -1, 1], 24)
    return {
        **obs,
        "choice": choice,
        "agree": agree[:, :, 0],
        "correct": task.correctness(directions),
        "pair": pair,
        "freq": rates,
    }


def analyze(r):
    # Input dimensions: model, cohort, arm, world, situation.
    costs = r["pair"]
    freq = r["freq"]
    lower = ~r["agree"]
    units = np.rint(costs * DENOM).astype(np.int64)
    np.testing.assert_allclose(units / DENOM, costs, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(
        units[:, :, 0], np.where(lower[:, :, None, :], units[:, :, 2], units[:, :, 1])
    )
    tail = np.array(
        [
            rand.exact(u[:, 1, 0], u[:, 2, 0], mask)
            for u, mask in zip(units, lower, strict=True)
        ],
        dtype=np.int64,
    )

    def append_expected(x):
        rate = lower.mean(-1).reshape(2, 2, *([1] * (x.ndim - 3)))
        random = x[:, :, 1] + rate * (x[:, :, 2] - x[:, :, 1])
        return np.concatenate([x, random[:, :, None]], axis=2)

    all_cost = append_expected(costs)
    rates = append_expected(freq).mean((1, 4))
    delta = all_cost - all_cost[:, :, :1]
    avg = delta.mean((1, 4))
    se = delta.std((1, 4), ddof=1) / np.sqrt(48)
    robust = (avg[:, :, 1:] >= -0.005 - 1e-12).all(-1)
    ok = (
        (avg[:, :, 0] >= 0.005)
        & robust
        & (rates[:, :, 0, 2] >= rates[:, :1, 0, 2] - 1e-12)
    )
    direct = (ok[:, [3, 5]] & (avg[:, [3, 5], 0] > 2 * se[:, [3, 5], 0])).all(-1)
    keep = direct & ok[:, 9] & (40 * tail[:, 0] < tail[:, 1])
    return {
        "tail": tail,
        "cost": all_cost.mean((1, 4)),
        "rates": rates,
        "delta": avg,
        "se": se,
        "keep": keep,
        "prediction": np.array([(avg[:, 9, 0] >= 0.005).any()]),
        "groupCost": all_cost.mean(4),
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[5996])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], z)
    groups = [trial(v, b) for b in (0, 1)]
    r = {k: np.stack([a[k] for a in groups], axis=1) for k in groups[0]}
    out = analyze(r)
    return {
        "run": 5997,
        "registration": plan.text.REG,
        "source": d.PINS[5996],
        "arms": (*plan.ARMS, "randomExpectation"),
        "models": d.feed.MODELS,
        "candidate": bool(out["keep"].all()),
        "axes": "Raw outcomes: model, cohort, 9 arms then R5982 axes. Mean cost and rates append exact randomized expectation. Tail gives inclusive favorable count and total per model. Correct: model, cohort, memory, notice.",
    }, {**r, **out}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
