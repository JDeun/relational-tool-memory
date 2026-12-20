"""R5833. Fit the price of null harm without viewing any transfer trajectories."""

import numpy as np
import rtm_failure_log_budget as budget

mix, base, io = budget.mix, budget.base, budget.io
REG = "850f634e81005c10644a5cb595ac3b1c838d5bfd"
DEST = io.ROOT / "rtm-autoresearch-5833-failure-log-penalty.json"
LAM = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0])
N = 4096
SEED = 583301


def adjust(prior, c, lam):
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("Invalid risk price")
    if lam == 0:
        return c.copy()
    # Full prior mixture is (model + lam * null)/(1+lam).
    # The null contributes probability 1/256 to every diagnostic vector.
    old = 256 * c["evidence"]
    retain = old / (old + lam)
    null = lam / (old + lam) / 2
    pos = retain * c["posterior"]
    neg = retain * (1 - c["posterior"])
    post = pos + null
    yes = (pos[:, None, None] * c["yes"] + null[:, None, None] * prior) / post[
        :, None, None
    ]
    no = (neg[:, None, None] * c["no"] + null[:, None, None] * prior) / (neg + null)[
        :, None, None
    ]
    mixed = budget.blend(prior, c["mixed"], retain[:, None, None])
    skip = base.best(mixed)
    check = post * base.best(yes) + (1 - post) * base.best(no) + base.fee / 8
    return {
        "posterior": post,
        "mixed": mixed,
        "yes": yes,
        "no": no,
        "pay": check < skip,
        "skipRisk": skip,
        "checkRisk": check,
        "evidence": (old + lam) / (256 * (1 + lam)),
    }


def upper(costs):
    if costs.ndim != 2 or costs.shape[1] < 2 or not np.isfinite(costs).all():
        raise ValueError("At least two batches required")
    return costs.mean(1) + 3 * costs.std(1, ddof=1) / np.sqrt(costs.shape[1])


def choose(costs):
    candidates = np.flatnonzero(upper(costs) <= budget.BUDGET)
    if not len(candidates):
        raise ValueError("No penalty passed")
    return int(candidates[0])


def development():
    rng = np.random.default_rng(SEED)
    a = rng.choice([0.25, 1.0, 3.0], size=N * 8)
    k = rng.choice([0, 2, 5, 7, 10], size=N * 8, p=[0.5, 0.125, 0.125, 0.125, 0.125])
    history, _, _ = base.single.task.sample(rng, a, k)
    return {
        "history": history.reshape(N, 8, 12),
        "tool": rng.permutation(np.arange(N) % 4),
        "flags": rng.random((N, 8)) < 0.5,
        "log": rng.random((N, 8)) < 0.5,
    }


def excess(prior, c):
    skipped = base.actual(prior, c["mixed"])
    checked = (
        0.5 * (base.actual(prior, c["yes"]) + base.actual(prior, c["no"]))
        + base.fee / 8
    )
    return np.where(c["pay"], checked, skipped) - base.best(prior)


def report():
    x = development()
    prior = base.single.task.prior(x["history"].reshape(-1, 12)).reshape(-1, 8, 3)
    shape = (2, len(mix.ARMS))
    costs = np.empty((*shape, len(LAM), N))
    bounds = np.empty((*shape, len(LAM)))
    pick = np.zeros(shape, int)
    for i, c in mix.policies(x, mix.plan.read()):
        for k, value in enumerate(LAM):
            costs[i][k] = excess(prior, adjust(prior, c, value))
        bounds[i] = upper(costs[i])
        pick[i] = choose(costs[i])
    if costs.min() < -1e-12:
        raise ValueError("Impossible gain on matched null")
    for a in (*range(7, 13), *range(14, 19)):
        np.testing.assert_array_equal(pick[0, a], pick[1, a])
    return (
        {
            "run": 5833,
            "registration": REG,
            "source": mix.plan.SOURCES,
            "arms": mix.ARMS,
            "grid": LAM.tolist(),
            "prices": LAM[pick].tolist(),
            "seed": SEED,
            "n": N,
            "axes": "costs=model,arm,lambda,batch; bounds=mean plus three SE; pick=first eligible index; prices=selected lambda",
        },
        {**x, "costs": costs, "bounds": bounds, "pick": pick, "prices": LAM[pick]},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
