"""R5697. Recalibrate the use of old evidence from independent historical cohorts."""

from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_population as pop

frozen, source, check = pop.frozen, pop.source, pop.check
trial, old, tool = pop.trial, pop.old, pop.tool
D, I, J = pop.D, pop.I, pop.J
REG = "c8e579d2f6874a01dca179d407844c51a853ae15"
LOCK = "3fdf73dd757390b6d4632ef986eb7d0ad5293e2e01590f861c163808711bf074"
DEST = check.ROOT / "rtm-autoresearch-5697-confirmation-source-stop_cohort.json"
RAW = DEST.with_suffix(".npz")
K = np.array([8, 32, 128])
GRID = np.arange(21) / 20
TEST = np.arange(1, 20, 3)
THETA = GRID[TEST]
SPLIT = len(pop.Q)
RATES = np.r_[pop.Q, [0.07, 0.24, 0.41, 0.59, 0.76, 0.93]]
ARMS = (
    "estimated",
    "fixed",
    "bothRecent",
    "directEstimated",
    "given",
    "directFixed",
    "directGiven",
)
GATES = ("adaptive", "unique", "matchedLimit", "oppositeLimit")


def binom(n, p):
    p = np.asarray(p)
    if p.ndim != 1 or not ((p >= 0) & (p <= 1)).all() or n <= 0:
        raise ValueError("Expected probability vector and positive count")
    x = np.arange(n + 1)
    b = (
        np.array([comb(n, i) for i in x], float)
        * p[:, None] ** x
        * (1 - p[:, None]) ** (n - x)
    )
    np.testing.assert_allclose(b.sum(1), 1.0, atol=1e-12, rtol=0)
    return b


def disagreement(q):
    # Independent, fair tie breaks within each of the two history segments.
    def majority(n):
        prob = binom(n, q)
        return prob[:, n // 2 + 1 :].sum(1) + 0.5 * prob[:, n // 2]

    a, b = majority(8), majority(4)
    return a * (1 - b) + b * (1 - a)


def mapping(k):
    # The product of two binomial tail probabilities has degree at most 12.
    # The model uses only this design calibration and the observed mismatch count.
    q, w = old.uniform(8)
    base = disagreement(q) @ w
    p = base + GRID * (1 - 2 * base)
    lik = binom(k, p)
    mean = (GRID @ lik) / lik.sum(0)
    scaled = mean * 20
    if (abs((scaled % 1) - 0.5) < 1e-10).any():
        raise ArithmeticError("Ambiguous rounding")
    idx = np.rint(scaled).astype(int)
    np.testing.assert_array_equal(idx + idx[::-1], 20)
    if np.any(np.diff(idx) < 0):
        raise ArithmeticError("Nonmonotone old evidence")
    return base, mean, idx


def law(k, rates):
    # Only the evaluator has the actual current and context prevalence.
    base = disagreement(rates).mean()
    p = base + THETA * (1 - 2 * base)
    _, _, idx = mapping(k)
    prob = binom(k, np.r_[p, 1 - p]) @ np.eye(21)[idx]
    prob = prob.reshape(2, len(THETA), -1)
    np.testing.assert_allclose(prob.sum(2), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(prob[0], prob[1, :, ::-1], atol=1e-12, rtol=0)
    return prob


def likelihood(k, n):
    def rises(x):
        z = x[:, None] + np.arange(21)
        z[:, 0] = 1
        return np.cumsum(np.log(z), axis=1)

    a, b = rises(k.astype(float)), rises(n - k.astype(float))

    # Axes are stay/reverse, effective count, terminal history, hypothetical truth.
    def evidence(a, b):
        return np.stack(
            (a[:, I + J] + b[:, 12 + D - I - J], a[:, 8 - I + J] + b[:, 4 + D + I - J])
        )

    log = np.stack((evidence(b, a), evidence(a, b)), -1)
    return np.exp(log - log.max((0, 3), keepdims=True))


def posterior(mass, p):
    x = (1 - p) * mass[0] + p * mass[1]
    return x[..., 1] / (x[..., 0] + x[..., 1])


def utility(table, rates=RATES):
    # Integrate prices and noisy probes after using each allowed prior.
    out = np.zeros((len(GRID), len(D), len(rates)))
    for n in tool.SIZES:
        x, w = pop.support(n, table, rates)
        u = likelihood(x, n)
        np.testing.assert_allclose(
            posterior(u, 0.2), pop.forecasts(x, n), rtol=0, atol=1e-12
        )
        for j, r in enumerate(GRID):
            p = posterior(u, r)
            act, p0, p1 = trial.cost._decision(p, frozen.PRICE)
            price = (act * frozen.PRICE).mean(-1)
            use = act.mean(-1)
            for y in range(2):
                s = 0.12 + 0.76 * y
                checked = (1 - s) * (p0 - y) ** 2 + s * (p1 - y) ** 2
                loss = price + use * checked + (1 - use) * (p - y) ** 2
                out[j] += loss.T @ w[:, y] / len(tool.SIZES)
    return out


def paths(policy, table, vote, rates=RATES):
    # Keep the three stopping policies frozen, including their verification costs.
    choices = policy[[0, pop.ARMS.index("recent"), frozen.VOTE]]
    flow = old.propagate(choices, rates)
    paid = (flow @ D.astype(float)) * old.COST[None, :, None, None]
    base = utility(table, rates)
    recent = pop.utility(table, rates, ("recent",))["recent"]

    def total(m, stop):
        return np.einsum("lrqh,ghq->glrq", flow[m], stop, optimize=True) + paid[m]

    return total(0, base), total(1, recent[None])[0], total(2, vote)


def by_condition(cost):
    # Average source accuracies within each law, then lengths. Preserve regime.
    return np.stack(
        [cost[..., :SPLIT].mean((-1, -3)), cost[..., SPLIT:].mean((-1, -3))]
    )


def score(pred, control, direct, prob):
    # pred/direct: law by grid by regime. control: law by regime.
    # prob: law by cohort size by match/opposite by true prevalence by grid.
    r = np.stack([1 - THETA, THETA], axis=-1)

    def parts(x):
        m = np.einsum("fgr,tr->ftg", x, r)
        adapt = np.einsum("fkotg,ftg->fkot", prob, m)
        fixed = m[:, None, None, :, 4]
        given = m[:, np.arange(len(TEST)), TEST][:, None, None]
        return adapt, fixed, given

    a, b, c = parts(pred)
    d, e, f = parts(direct)
    recent = (control @ r.T)[:, None, None]
    return np.stack(np.broadcast_arrays(a, b, recent, d, c, e, f), -1)


def gates(values):
    # values: backbone seed law cohortSize context theta arm
    x = values[:, :, :, 1]
    gain = x[..., 1] - x[..., 0]
    direct = x[..., 3] - x[..., 0]
    return np.stack(
        (
            gain[..., 0, :].mean(-1) >= 0.001,
            direct[..., 0, :].mean(-1) >= 0.0001,
            gain[..., 0, :].min(-1) >= -0.001,
            gain[..., 1, :].min(-1) >= -0.001,
        ),
        axis=-1,
    )


def report():
    source.prev.verify(pop.DEST, LOCK)
    source.prev.verify(frozen.DEST, pop.local.LOCK)
    policy, table = frozen.load()
    prob = np.array([[law(int(k), q) for k in K] for q in (pop.Q, RATES[SPLIT:])])
    direct = np.asarray([r ^ c for _, _, r, c in np.ndindex(4, 2, 2, 2)], float)
    vote = utility(direct)
    with np.load(pop.RAW) as v:
        ref = v["scores"]
    shape = (2, 3, len(GRID), 4, 2, len(RATES))
    internal = np.empty(shape)
    external = np.empty(shape)
    recent = np.empty((2, 3, 4, 2, len(RATES)))
    values = np.empty((2, 3, 2, len(K), 2, len(TEST), len(ARMS)))
    for b, s in np.ndindex(2, 3):
        h, a, d = paths(policy[b, s], table[b, s, 0], vote)
        for data, index in (
            (h[4], 0),
            (d[4], frozen.VOTE),
            (a, pop.ARMS.index("bothRecent")),
        ):
            np.testing.assert_allclose(
                data[..., :SPLIT], ref[b, s, index], atol=1e-12, rtol=0
            )
        internal[b, s], recent[b, s], external[b, s] = h, a, d
        values[b, s] = score(by_condition(h), by_condition(a), by_condition(d), prob)
        print(old.NAMES[b], s, "R5696 reproduced", flush=True)
    if not np.isfinite(values).all() or not (values >= 0).all():
        raise ArithmeticError("Invalid losses")
    point = gates(values)
    raw = {
        "internal": internal,
        "external": external,
        "recent": recent,
        "values": values,
        "point": point,
        "law": prob,
    }
    for k in K:
        _, mean, idx = mapping(int(k))
        raw["posterior" + str(k)] = mean
        raw["index" + str(k)] = idx
    doc = {
        "run": 5697,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "names": old.NAMES,
        "seeds": frozen.fit.SEEDS,
        "gates": GATES,
        "length": tool.LENGTH,
        "rates": RATES.tolist(),
        "split": SPLIT,
        "prior": GRID.tolist(),
        "cohort": K.tolist(),
        "theta": THETA.tolist(),
        "base": mapping(8)[0],
        "mean": values.mean(-2).tolist(),
        "point": point.tolist(),
        "worst": (values[..., 0] - values[..., 1]).max(-1).tolist(),
        "axes": {
            "internal": "backbone seed prior length stay/reverse accuracy",
            "external": "as internal, using teacher and direct votes",
            "recent": "as internal, with no prior axis",
            "values": "backbone seed rateLaw cohort match/opposite theta arm",
            "law": "rateLaw cohort match/opposite theta prior",
            "mean": "as values, averaged across theta",
            "worst": "maximum estimated minus fixed loss across theta",
            "point": "backbone seed rateLaw gate for 32 historical environments",
            "index": "prior grid index by mismatch count within each cohort size",
            "posterior": "mean reversal probability before rounding by mismatch count",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "arms",
            "names",
            "seeds",
            "gates",
            "length",
            "rates",
            "split",
            "prior",
            "cohort",
            "theta",
        ),
    )
