"""R5696. Integrate all histories and reports in the locked local generator."""

from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_outcome as local
import rtm_carry_online_budget_confirmation_source_stop_reference as independent

frozen, source, check = local.frozen, local.source, local.check
old, trial, tool = frozen.old, frozen.trial, frozen.tool
REG = "7d584907ddc91b17d6ea568ec5c63adebaa6cfed"
LOCK = "e7bd55dd2c78cf736b80761813f996539d81925fea856da41a20929d43495b8c"
DEST = check.ROOT / "rtm-autoresearch-5696-confirmation-source-stop_population.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*local.ARMS, "lateRecent", "bothRecent", "lateStay")
GATES = (*local.GATES, "oldAcrossStages", "oldHarmIfReversed")
Q = np.array(tool.RATES)
D, I, J = np.nonzero(trial.MASK)
ROOTS = np.array([0.8, 0.2])


def counts(n):
    # Counts of (first bit, reported relation) in lexicographic order.
    if not isinstance(n, int) or n < 1:
        raise ValueError("Positive number of source pairs required")
    rows = np.array(
        [
            (a, b, c, n - a - b - c)
            for a in range(n + 1)
            for b in range(n + 1 - a)
            for c in range(n + 1 - a - b)
        ]
    )
    ways = np.array(
        [comb(n, a) * comb(n - a, b) * comb(n - a - b, c) for a, b, c, _ in rows], float
    )
    return rows, ways


def support(n, table, rates):
    """Joint measure of effective count and truth at each actual accuracy."""
    rates = np.asarray(rates)
    if (
        table.shape != (32,)
        or not ((table >= 0) & (table <= 1)).all()
        or rates.ndim != 1
        or not ((rates >= 0) & (rates <= 1)).all()
    ):
        raise ValueError("Invalid reader or rates")
    rows, ways = counts(n)
    parity = rows[:, 1] + rows[:, 3]
    r = np.arange(2)
    hits = np.where(r[None], parity[:, None], n - parity[:, None])
    per_truth = (
        ways[:, None, None]
        * (0.5**n)
        * (rates ** hits[..., None])
        * ((1 - rates) ** (n - hits[..., None]))
    )
    np.testing.assert_allclose(per_truth.sum(0), 1, rtol=0, atol=1e-12)
    weights = []
    values = []
    for kind, c in np.ndindex(4, 2):
        # No latent label selects a pair reading. Only the evaluator weights outcomes.
        lookup = table[kind * 8 + 2 * np.arange(4) + c]
        # Aggregate identical contributions before floating point multiplication.
        vals, index = np.unique(lookup, return_inverse=True)
        values.append((rows @ np.eye(len(vals), dtype=np.int64)[index]) @ vals)
        weights.append(per_truth[:, r ^ c] / 16)
    x, idx = np.unique(np.concatenate(values), return_inverse=True)
    w = np.zeros((len(x), 2, len(rates)))
    np.add.at(w, idx, np.concatenate(weights))
    np.testing.assert_allclose(w.sum(0), 0.5, rtol=0, atol=1e-12)
    if not ((x >= 0) & (x <= n)).all():
        raise ArithmeticError("Impossible vote count")
    return x, w


def forecasts(k, n, prior="mix"):
    # Beta prediction common to both truth values. The other modes remove
    # all old hits at the final read, or prohibit a reversal at that read.
    def rising(x):
        a = x[:, None] + np.arange(21)
        a[:, 0] = 1
        return np.cumsum(np.log(a), axis=-1)

    a, b = rising(k.astype(float)), rising(n - k.astype(float))

    def model(a, b):
        if prior == "recent":
            return a[:, J] + b[:, 4 + D - J]
        u = a[:, I + J] + b[:, 12 + D - I - J]
        if prior == "stay":
            return u
        if prior != "mix":
            raise ValueError("Unknown history model")
        v = a[:, 8 - I + J] + b[:, 4 + D + I - J]
        return np.logaddexp(np.log(0.8) + u, np.log(0.2) + v)

    return np.exp(-np.logaddexp(0.0, model(b, a) - model(a, b)))


def risk(x, w, n, prior):
    p = forecasts(x, n, prior)
    inspect, p0, p1 = trial.cost._decision(p, frozen.PRICE)
    # Average over the two possible prices and both responses to a paid probe.
    rate = inspect.mean(-1)
    price = (inspect * frozen.PRICE).mean(-1)
    out = np.zeros((len(D), w.shape[-1]))
    for y in range(2):
        hit = 0.12 + 0.76 * y
        checked = (1 - hit) * (p0 - y) ** 2 + hit * (p1 - y) ** 2
        loss = (1 - rate) * (p - y) ** 2 + rate * checked + price
        out += loss.T @ w[:, y]
    return out


def utility(table, rates, priors):
    values = {k: np.zeros((len(D), len(rates))) for k in priors}
    for n in tool.SIZES:
        x, w = support(n, table, rates)
        for k in priors:
            values[k] += risk(x, w, n, k) / len(tool.SIZES)
    return values


def crossover(diff):
    # Fraction of reversed environments where expected costs are equal.
    # -1 means no unique tie within the range of fractions.
    a, b = np.moveaxis(diff, -1, 0)
    cut = np.divide(a, a - b, out=np.full_like(a, -1.0, dtype=float), where=(a != b))
    return np.where((cut >= 0) & (cut <= 1), cut, -1.0)


def evaluate(policy, table, rates):
    # The last three controls keep either the learned or recent-only
    # stopping arm. No future observations influence the stopping policy.
    extra = policy[[0, ARMS.index("recent"), 0]]
    choices = np.concatenate((policy, extra))
    mass = old.propagate(choices, rates)
    selected = utility(table[0], rates, ("mix", "recent", "stay"))
    individual = utility(table[1], rates, ("mix",))["mix"]
    direct = np.asarray([r ^ c for _, _, r, c in np.ndindex(4, 2, 2, 2)], float)
    vote = utility(direct, rates, ("mix",))["mix"]
    stop = np.broadcast_to(selected["mix"], (len(ARMS), len(D), len(rates))).copy()
    stop[frozen.VOTE] = vote
    stop[frozen.IND] = individual
    stop[-3:-1] = selected["recent"]
    stop[-1] = selected["stay"]
    purchase = mass @ D.astype(float)
    charge = purchase * old.COST[None, :, None, None]
    value = np.einsum("alrqh,ahq->alrq", mass, stop, optimize=True) + charge
    np.testing.assert_array_equal(purchase[0], purchase[-3])
    np.testing.assert_array_equal(purchase[ARMS.index("recent")], purchase[-2])
    np.testing.assert_allclose(value[-2, :, 0], value[-2, :, 1], rtol=0, atol=1e-12)
    for d in range(9):
        np.testing.assert_allclose(
            purchase[ARMS.index(f"fixed{d}")], d, rtol=0, atol=1e-12
        )
    return value, purchase, stop[[0, frozen.VOTE, frozen.IND, -3, -1]]


def report():
    source.prev.verify(local.DEST, LOCK)
    source.prev.verify(frozen.DEST, local.LOCK)
    policy, table = frozen.load()
    scores = np.empty((2, 3, len(ARMS), 4, 2, len(Q)))
    count = np.empty_like(scores)
    losses = np.empty((2, 3, 5, len(D), len(Q)))
    errors = np.empty((2, 3))
    for b, s in np.ndindex(2, 3):
        scores[b, s], count[b, s], losses[b, s] = evaluate(policy[b, s], table[b, s], Q)
        ref = independent.reference(policy[b, s, frozen.VOTE], Q)
        errors[b, s] = abs(ref - scores[b, s, frozen.VOTE]).max()
        np.testing.assert_allclose(ref, scores[b, s, frozen.VOTE], rtol=0, atol=1e-10)
        print(old.NAMES[b], s, "check", errors[b, s], flush=True)
    if not np.isfinite(scores).all() or not (scores >= 0).all():
        raise ArithmeticError("Invalid losses")
    regimes = scores.mean((3, 5))
    mean = regimes @ ROOTS
    gain = mean[:, :, 1:] - mean[:, :, :1]
    contrast = regimes[:, :, 1:] - regimes[:, :, :1]
    cuts = crossover(contrast)
    both = ARMS.index("bothRecent") - 1
    gates = np.concatenate(
        (
            local.gates(gain[..., : len(local.ARMS) - 1]),
            (gain[..., both : both + 1] >= 0.001),
            (contrast[..., both : both + 1, 1] <= -0.001),
        ),
        axis=-1,
    )
    with np.load(local.RAW) as f:
        observed = f["scores"][..., 5].mean(0)
    gap = observed - mean[:, :, : len(local.ARMS)]
    raw = {
        "scores": scores,
        "checks": count,
        "losses": losses,
        "referenceError": errors,
        "states": np.stack((D, I, J), axis=-1),
        "regimes": regimes,
        "mean": mean,
        "gain": gain,
        "crossover": cuts,
        "point": gates,
        "empiricalMinusExpected": gap,
    }
    doc = dict(
        run=5696,
        registration=REG,
        source=LOCK,
        arms=ARMS,
        names=old.NAMES,
        seeds=frozen.fit.SEEDS,
        gates=GATES,
        length=tool.LENGTH,
        rates=tool.RATES,
        weights=ROOTS.tolist(),
        axes={
            "scores": "backbone seed arm length stay/reverse accuracy",
            "checks": "as scores, expected number of extra history checks",
            "regimes": "backbone seed arm stay/reverse",
            "states": "depth oldHits recentHits",
            "losses": "backbone seed final rule (hidden, vote, individual, recent, stay) state accuracy, current cost only",
            "mean": "backbone seed arm",
            "gain": "control minus hidden, omitting hidden",
            "crossover": "reversal fraction at tie with hidden, -1 if no unique tie, omitting hidden",
            "point": "backbone seed gate",
            "empiricalMinusExpected": "backbone seed original R5695 arm",
        },
        **{
            k: raw[k].tolist()
            for k in (
                "mean",
                "regimes",
                "gain",
                "point",
                "crossover",
                "empiricalMinusExpected",
                "referenceError",
            )
        },
    )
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
            "weights",
        ),
    )
