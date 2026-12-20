"""R5830. Allocate an expected loss budget over possible diagnostic strings."""

import numpy as np
import rtm_failure_log_mixture as mix

io = mix.plan.io
base = mix.plan.transfer.base
BUDGET = 0.0008
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEED = 583001
REG = "690876631cb73a5225de4a0edb910e5c88a69d00"
DEST = io.ROOT / "rtm-autoresearch-5830-failure-log-budget.json"
ARMS = tuple("bounded_" + x for x in mix.ARMS) + mix.ARMS


def blend(prior, p, w):
    return (1 - w) * prior + w * p


def after(prior, c, weight, reply):
    if not np.isin(reply, [0, 1, 2]).all() or not np.isin(weight, WEIGHTS).all():
        raise ValueError("Unknown reply or mixing rate")
    selected = c["mixed"].copy()
    for bit, key in ((0, "no"), (1, "yes")):
        selected[reply == bit] = c[key][reply == bit]
    return blend(prior, selected, weight[:, None, None])


def optimize(prior, c):
    blind = base.best(prior)
    post = c["posterior"]
    limit = BUDGET * 256 * c["evidence"]
    if not np.isfinite(limit).all() or (limit <= 0).any():
        raise ValueError("Invalid likelihood")
    unavoidable = base.fee / 8
    n = len(prior)
    best = np.full(n, np.inf)
    penalty = np.zeros(n)
    weight = np.zeros(n)
    buy = np.zeros(n, bool)
    for check in (False, True):
        for w in WEIGHTS:
            if check:
                yes = blend(prior, c["yes"], w)
                no = blend(prior, c["no"], w)
                cost = (
                    post * base.actual(c["yes"], yes)
                    + (1 - post) * base.actual(c["no"], no)
                    + unavoidable
                )
                risk = (
                    0.5 * (base.actual(prior, yes) + base.actual(prior, no))
                    + unavoidable
                )
            else:
                proposal = blend(prior, c["mixed"], w)
                cost = base.actual(c["mixed"], proposal)
                risk = base.actual(prior, proposal)
            excess = risk - blind
            update = (excess <= limit + 1e-12) & (cost < best - 1e-12)
            best[update] = cost[update]
            penalty[update] = excess[update]
            weight[update] = w
            buy[update] = check
    if not np.isfinite(best).all() or (penalty < -1e-12).any():
        raise ArithmeticError("Missing fallback or negative excess")
    return {
        "pay": buy,
        "weight": weight,
        "penalty": penalty,
        "expected": best,
        "limit": limit,
    }


def enumerate_null():
    rng = np.random.default_rng(583000)
    n = 64
    z = np.tile(np.indices((2,) * 8, dtype=np.uint8).reshape(8, -1).T, (n, 1))
    p = np.repeat(rng.dirichlet([0.75, 1.0, 1.25], size=(n, 8)), 256, axis=0)
    rates = np.repeat(rng.uniform(0.02, 0.98, size=(n, 3)), 256, axis=0)
    weights = np.repeat(rng.dirichlet([1.0, 1.0, 1.0], size=n), 256, axis=0)
    c = mix.combine(p, z, rates, weights)
    result = optimize(p, c)
    sums = c["evidence"].reshape(n, 256).sum(1)
    mean_limit = result["limit"].reshape(n, 256).mean(1)
    harm = result["penalty"].reshape(n, 256).mean(1)
    np.testing.assert_allclose(sums, 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(mean_limit, BUDGET, atol=1e-12, rtol=0)
    if np.any(harm > BUDGET + 1e-12):
        raise ArithmeticError("Null budget violated")
    return {"mass": sums, "meanLimit": mean_limit, "estimatedHarm": harm}


def check_recovery(x, tables):
    subset = {k: v[:64].copy() for k, v in x.items()}
    prior = base.single.task.prior(subset["history"].reshape(-1, 12)).reshape(-1, 8, 3)

    def compute():
        return [
            optimize(prior, c) for idx, c in mix.policies(subset, tables) if idx[1] == 0
        ]

    clean = compute()
    subset["flags"][:, -1] ^= True
    damaged = compute()
    subset["flags"][:, -1] = x["flags"][:64, -1]
    repaired = compute()
    for a, b in zip(clean, repaired, strict=True):
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    return np.array(
        [
            (a["weight"] != b["weight"]).sum()
            for a, b in zip(clean, damaged, strict=True)
        ]
    )


def report():
    audit = enumerate_null()
    x, _ = mix.plan.blind.generate(SEED)
    for seed in (582102, 582701):
        previous, _ = mix.plan.blind.generate(seed)
        if set(map(bytes, x["history"])) & set(map(bytes, previous["history"])):
            raise ValueError("Duplicate assessment history")
    tables = mix.plan.read()
    changed = check_recovery(x, tables)
    n = len(mix.ARMS)
    shape = (2, n, len(x["flags"]))
    out = {k: np.empty(shape, dtype=float) for k in ("expected", "penalty", "limit")}
    out["pay"] = np.empty((2, 2 * n, shape[-1]), bool)
    out["weight"] = np.ones_like(out["pay"], dtype=float)
    prior = base.single.task.prior(x["history"].reshape(-1, 12)).reshape(-1, 8, 3)
    for (j, a), c in mix.policies(x, tables):
        bounded = optimize(prior, c)
        for key, value in bounded.items():
            out[key][j, a] = value
        out["pay"][j, n + a] = c["pay"]
    return (
        {
            "run": 5830,
            "registration": REG,
            "seed": SEED,
            "arms": ARMS,
            "frozen": mix.plan.SOURCES,
            "limit": BUDGET,
            "maxExpectedHarm": float(audit["estimatedHarm"].max()),
            "changed": changed.tolist(),
            "restored": 0,
            "axes": "pay and weight=model,arm,batch; expected,penalty,limit only first 19 bounded policies; mass,estimatedHarm,meanLimit=64 synthetic prior groups integrated over 256 logs",
        },
        {**audit, **x, **out},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
