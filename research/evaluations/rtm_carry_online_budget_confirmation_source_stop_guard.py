"""R5698. Limit both stay and reversal regret before consulting other environments."""

from itertools import combinations

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_cohort as cohort
from rtm_carry_online_budget_confirmation_source_stop_dual import dual

pop, old, frozen = cohort.pop, cohort.old, cohort.frozen
source, check = pop.source, pop.check
REG = "6e0b046d6f0ed2c173c895ce37e6c37ce45e7e21"
LOCK = "c3a4a03657e080ebed63c887517643d26067cbf2c79add5441f613875eda387d"
DEST = check.ROOT / "rtm-autoresearch-5698-confirmation-source-stop_guard.json"
RAW = DEST.with_suffix(".npz")
CAP = 0.00075
GRID = cohort.GRID
RATES = np.array([0.03, 0.17, 0.29, 0.46, 0.54, 0.71, 0.83, 0.97])
THETA = np.array([0.01, 0.10, 0.25, 0.45, 0.55, 0.75, 0.90, 0.99])
ARMS = (
    "guard",
    "fixed",
    "unrestricted",
    "bothRecent",
    "constantGuard",
    "directGuard",
    "directConstant",
    "directFixed",
)
GATES = ("mean", "matchedLimit", "oppositeLimit", "adopt", "history", "unique")


def optimize(costs, priors=GRID, cap=CAP):
    """Find optimum distributions on at most two candidate policies."""
    costs = np.asarray(costs, float)
    priors = np.asarray(priors, float)
    if (
        costs.ndim != 2
        or costs.shape[1] != 2
        or not np.isfinite(costs).all()
        or not (costs == 0).all(1).any()
        or not 0 < cap < np.inf
        or priors.ndim != 1
        or not priors.size
        or not ((priors >= 0) & (priors <= 1)).all()
    ):
        raise ValueError("Expected two regime contrasts, a zero row and positive cap")
    eye = np.eye(len(costs))
    vertices = list(eye[(costs <= cap).all(1)])
    # Both constraints tight implies positive expected excess loss cap.
    # The baseline is feasible with zero loss, so unique support size >=3
    # can never be needed. Enumerate pure actions before pair intersections.
    for i, j in combinations(range(len(costs)), 2):
        for h in range(2):
            a, b = costs[[i, j], h]
            if (a < cap < b) or (b < cap < a):
                t = (cap - a) / (b - a)
                w = (1 - t) * eye[i] + t * eye[j]
                if (w @ costs <= cap + 1e-14).all():
                    vertices.append(w)
    vertices = np.stack(vertices)
    directions = np.array((1 - priors, priors))
    risk = vertices @ costs @ directions
    score = risk.min(0)
    index = np.argmax(risk <= score + 1e-14, axis=0)
    pick = vertices[index]
    result = (pick @ costs * directions.T).sum(1)
    reference = dual(costs, priors, cap)
    err = abs(result - reference).max()
    if err > 1e-10 or not (pick @ costs <= cap + 1e-13).all():
        raise ArithmeticError("Constraint or duality violation")
    np.testing.assert_allclose(pick.sum(1), 1.0, atol=1e-14, rtol=0)
    return pick, err


def train(policy, read):
    # Degree <= 32 = old 8 + recent 12 + current reports 12.
    # Conditional on any realized reports the choice and charge don't use q.
    q, w = old.uniform(18)
    direct = np.asarray([r ^ c for _, _, r, c in np.ndindex(4, 2, 2, 2)], float)
    vote = cohort.utility(direct, q)
    risk = np.empty((2, 3, 2, len(GRID), 2))
    weights = np.empty((2, 3, 2, len(GRID), len(GRID)))
    gap = np.empty((2, 3, 2))
    for b, s in np.ndindex(2, 3):
        a, _, d = cohort.paths(policy[b, s], read[b, s, 0], vote, q)
        for j, t in enumerate((a, d)):
            cells = t.mean(1) @ w
            risk[b, s, j] = cells
            weights[b, s, j], gap[b, s, j] = optimize(cells - cells[4])
    return risk, weights, gap


def distribution(rates, theta):
    # Archive disagreement produces only an index, no oracle drift feature.
    neutral = cohort.disagreement(rates).mean()
    p = neutral + (1 - 2 * neutral) * theta
    x = cohort.binom(32, np.r_[p, 1 - p]) @ np.eye(21)[cohort.mapping(32)[2]]
    return x.reshape(2, len(theta), len(GRID))


def compare(h, a, d, weights, rates, theta):
    # Forecasting selects one action before a current probe, with no extra
    # observations. Evaluate the mixture by linearity of expected cost.
    prob = distribution(rates, theta)
    regimes = np.column_stack([1 - theta, theta])

    def value(x):
        return x.mean((-1, -3)) @ regimes.T

    def apply(x, w):
        return np.einsum("otg,gv,vt->ot", prob, w, x, optimize=True)

    ih, ia, idirect = map(value, (h, a, d))
    wh, wd = weights
    result = np.broadcast_arrays(
        apply(ih, wh),
        ih[4],
        apply(ih, np.eye(len(GRID))),
        ia,
        wh[10] @ ih,
        apply(idirect, wd),
        wd[10] @ idirect,
        idirect[4],
    )
    return np.stack(result, -1)


def gates(x):
    # x is backbone, seed, match/opposite, theta, arm.
    gain = x[..., 1] - x[..., 0]
    matched = x[:, :, 0].mean(2)
    mean = matched[..., 1] - matched[..., 0] >= 0.001
    limits = gain.min(-1) >= -0.001
    return np.stack(
        (
            mean,
            limits[..., 0],
            limits[..., 1],
            mean & limits.all(-1),
            matched[..., 4] - matched[..., 0] >= 0.0001,
            matched[..., 5] - matched[..., 0] >= 0.0001,
        ),
        axis=-1,
    )


def report():
    source.prev.verify(cohort.DEST, LOCK)
    source.prev.verify(frozen.DEST, pop.local.LOCK)
    policy, read = frozen.load()
    risk, w, gap = train(policy, read)
    print("train-only dual gap", gap.max(), flush=True)
    direct = np.asarray([r ^ c for _, _, r, c in np.ndindex(4, 2, 2, 2)], float)
    vote = cohort.utility(direct, RATES)
    h = np.empty((2, 3, len(GRID), 4, 2, len(RATES)))
    a = np.empty((2, 3, 4, 2, len(RATES)))
    d = np.empty_like(h)
    for b, s in np.ndindex(2, 3):
        h[b, s], a[b, s], d[b, s] = cohort.paths(
            policy[b, s], read[b, s, 0], vote, RATES
        )
    with np.load(cohort.RAW) as v:
        prior = (v["internal"], v["recent"], v["external"])
        previous = v["values"][:, :, :, 1]
    rules = [cohort.RATES[: cohort.SPLIT], cohort.RATES[cohort.SPLIT :], RATES]
    inputs = [
        tuple(x[..., : cohort.SPLIT] for x in prior),
        tuple(x[..., cohort.SPLIT :] for x in prior),
        (h, a, d),
    ]
    values = []
    raw = {
        "training": risk,
        "weights": w,
        "gap": gap,
        "testInternal": h,
        "testRecent": a,
        "testExternal": d,
    }
    for i, (data, rates) in enumerate(zip(inputs, rules, strict=True)):
        theta = cohort.THETA if i < 2 else THETA
        y = np.empty((2, 3, 2, len(theta), len(ARMS)))
        for b, s in np.ndindex(2, 3):
            y[b, s] = compare(*(x[b, s] for x in data), w[b, s], rates, theta)
        if i < 2:
            for idx, prev in ((1, 1), (2, 0), (3, 2), (7, 5)):
                np.testing.assert_allclose(
                    y[..., idx], previous[:, :, i, ..., prev], rtol=0, atol=1e-12
                )
        if not np.isfinite(y).all() or not (y >= 0).all():
            raise ArithmeticError("Bad score")
        raw[f"values{i}"] = y
        raw[f"law{i}"] = distribution(rates, theta)
        values.append(y)
    means = np.stack([x.mean(-2) for x in values], axis=2)
    worst = np.stack([(x[..., 0] - x[..., 1]).max(-1) for x in values], axis=2)
    point = np.stack([gates(x) for x in values], axis=2)
    raw.update(mean=means, worst=worst, point=point)
    doc = {
        "run": 5698,
        "source": LOCK,
        "registration": REG,
        "arms": ARMS,
        "gates": GATES,
        "cap": CAP,
        "prior": GRID.tolist(),
        "names": old.NAMES,
        "seeds": frozen.fit.SEEDS,
        "novelQ": RATES.tolist(),
        "novelTheta": THETA.tolist(),
        "previousQ": cohort.RATES.tolist(),
        "split": cohort.SPLIT,
        "previousTheta": cohort.THETA.tolist(),
        "mean": means.tolist(),
        "worst": worst.tolist(),
        "point": point.tolist(),
        "maxGap": float(gap.max()),
        "axes": {
            "training": "backbone seed internal/direct prior stay/reverse under uniform source rate",
            "weights": "backbone seed internal/direct archive index candidate probability",
            "values": "backbone seed match/opposite theta arm, suffix 0 and 1 denote previous laws, 2 new",
            "mean": "backbone seed law match/opposite arm",
            "point": "backbone seed law gate",
            "worst": "backbone seed law match/opposite, maximum guard minus fixed",
            "testInternal": "backbone seed prior length stay/reverse novel accuracy",
            "testExternal": "as testInternal",
            "testRecent": "as testInternal without prior axis",
            "law": "match/opposite theta estimated prior",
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
            "source",
            "registration",
            "arms",
            "gates",
            "cap",
            "prior",
            "names",
            "seeds",
            "novelQ",
            "novelTheta",
            "previousQ",
            "split",
            "previousTheta",
        ),
    )
