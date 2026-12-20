"""R5778. A generator-informed decision limit for a 32-observation public ledger."""

import numpy as np
import rtm_rounding_backbone_score as trial
from rtm_carry_online_budget_confirmation_source_frontier import store_results

data = trial.data
REG = "bd9ca5674bb44e4038e30d28182151940b14bd96"
SHA = (
    "6a81e9923b8dfb5fd90e4568479cf492f701a4dc83331fe8f7c92a7182a7b7e4",
    "c7be9cea3780a7090e271d72542b1ad53b9dcc5954b62a7e256f4f22ada82490",
)
DEST = trial.DEST.with_name("rtm-autoresearch-5778-rounding-limit.json")
ARMS = ("hmm", "generator", "family", "individual")
KEYS = ("run", "registration", "sources", "arms", "families")


def catalogue():
    t = np.arange(33)
    stable = [np.full(33, r) for r in data.RATES]
    sudden = [
        np.where(t < j, a, b)
        for j in range(17, 32)
        for a, b in ((0.50, 0.99), (0.99, 0.50))
    ]
    gradual = [np.linspace(0.50, 0.99, 33), np.linspace(0.99, 0.50, 33)]
    recovery = [
        np.where((t >= 8) & (t < j), b, a)
        for j in range(25, 32)
        for a, b in ((0.50, 0.99), (0.99, 0.50))
    ]
    groups = [stable, sudden, gradual, recovery]
    return (
        np.concatenate(groups),
        np.repeat(np.arange(4), list(map(len, groups))),
        np.concatenate([np.full(len(g), 0.25 / len(g)) for g in groups]),
    )


def posteriors(x, labels=None):
    paths, groups, prior = catalogue()
    same = x[:, :, 8].astype(float)
    if x.shape[1:] != (32, 9) or not np.array_equal(
        same, (x[:, :, :4] == x[:, :, 4:8]).all(-1)
    ):
        raise ValueError("Invalid observation ledger")
    p = paths[:, :-1]
    ll = same @ np.log(p).T + (1 - same) @ np.log1p(-p).T + np.log(prior)
    # Under every path, each concrete ordered signature pair carries
    # an additional 1/8 (same), or 1/56 (different). These factors cancel.
    full = same @ np.log(p / 8).T + (1 - same) @ np.log((1 - p) / 56).T + np.log(prior)
    np.testing.assert_allclose(full - full[:, :1], ll - ll[:, :1], atol=1e-11, rtol=0)
    if labels is not None:
        if labels.shape != (len(x),) or not np.isin(labels, groups).all():
            raise ValueError("Unexpected family")
        ll = np.where(labels[:, None] == groups, ll, -np.inf)
    weights = np.exp(ll - ll.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ paths[:, -1], weights


def evaluate(x, path, costs):
    n = len(x) // 4
    labels = np.repeat(np.arange(4), n)
    paths, groups, _ = catalogue()
    hidden, posterior = posteriors(x)
    provided, conditional = posteriors(x, labels)
    for label in range(4):
        # Check membership after the predictions. Never pass an individual path.
        candidates = paths[groups == label]
        distance = np.abs(path[labels == label, None] - candidates).max(-1)
        if not (distance.min(1) < 1e-12).all():
            raise ValueError("Path is absent from preregistered family")
    truth = path[:, 32]
    estimates = np.stack([data.direct(x)[-1], hidden, provided, truth])
    choices = data.select(estimates, costs)
    # Realized mixture at the actual individual rate, independent of the estimator.
    loss = truth * costs[0, choices] + (1 - truth) * costs[1, choices]
    # Conditional expectations integrate out the unknown regime. Compare only
    # estimators which have no more information than the conditioning set.
    exp = []
    for index in (1, 2):
        r = estimates[index]
        risk = r * costs[0, choices] + (1 - r) * costs[1, choices]
        if (risk[index] > risk[:index] + 1e-12).any():
            raise ArithmeticError("Conditional Bayes decision dominated")
        exp.append(risk[0] - risk[index])
    if (loss[3] > loss[:3] + 1e-12).any():
        raise ArithmeticError("Incorrect individual optimum")
    return {
        "estimates": estimates,
        "choices": choices,
        "loss": loss,
        "posterior": posterior,
        "conditional": conditional,
        "expectedGain": np.stack(exp),
    }


def report():
    first = data.base.pred.locked(trial.score.DEST, SHA[0])
    second = data.base.pred.locked(trial.DEST, SHA[1])
    old = data.base.pred.locked(trial.pack.exp.DEST, trial.score.SHA)
    new = data.base.pred.locked(trial.pack.DEST, trial.INPUTS)
    np.testing.assert_allclose(first["costs"], second["costs"], rtol=0, atol=1e-12)
    costs = first["costs"][..., 0]
    rows = [
        evaluate(x, v["path"], costs)
        for x, v in ((old["x"], first), (new["x"][trial.CLEAN], second))
    ]
    raw = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    losses = raw["loss"]
    np.testing.assert_allclose(
        losses[0, 0], first["obs"][0, 7, :, 0], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        losses[1, 0], second["obs"][0, 0, -1, :, 0], rtol=0, atol=1e-12
    )
    means = losses.mean(-1)
    gain = means[:, 0] - means[:, 1]
    delta = (losses[:, 0] - losses[:, 1]).reshape(2, 4, -1)
    se = np.sqrt(delta.var(axis=-1, ddof=1).sum(-1) / data.N) / 4
    remaining = (means[:, 1] - means[:, 3]) / (means[:, 0] - means[:, 3])
    families = losses.reshape(2, 4, 4, -1).mean(-1)
    return (
        {
            "run": 5778,
            "registration": REG,
            "sources": SHA,
            "arms": ARMS,
            "families": data.FAMILIES,
            "means": means.tolist(),
            "gain": gain.tolist(),
            "pairedSE": se.tolist(),
            "unrecovered": remaining.tolist(),
            "byFamily": families.tolist(),
            "gainPrediction": (gain >= 0.001).tolist(),
            "gapPrediction": (remaining >= 0.5).tolist(),
            "conditionalImprovement": raw["expectedGain"].mean(-1).tolist(),
            "axes": "means=trial [5773,5777],arm; byFamily=trial,arm,family; expectedGain=trial,[hidden,disclosed],history; posterior=trial,history,path",
        },
        {
            **raw,
            "costs": costs,
            "means": means,
            "byFamily": families,
            "paths": catalogue()[0],
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
