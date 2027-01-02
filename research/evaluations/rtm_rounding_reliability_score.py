"""R5773. Open the next-step retention rates only after pinning all decisions."""

import numpy as np
import rtm_rounding_reliability as exp
from rtm_carry_online_budget_confirmation_source_frontier import store_results

data = exp.data
LOCK = "ebcfef33215215d58720f76a0ab51d4a88dfb566"
SHA = "936d90288b1758448f7dc498a32781d0747cfd5cc6230b11b2807dd0f8918126"
DEST = exp.DEST.with_name("rtm-autoresearch-5773-rounding-reliability-score.json")
COLS = ("loss", "mseRate", "probes", "brierOutput", "causeError", "badLoss")
KEYS = (
    "run",
    "registration",
    "predictionLock",
    "predictionHash",
    "arms",
    "seeds",
    "families",
    "columns",
)


def completed_costs():
    # Truth from the distinct native operation, including interventions and Brier.
    actual = data.base.pred.locked(data.base.trial.DEST, data.base.SCORE)
    plan = data.base.plan_all()
    old, now = plan["pairs"].T
    assert tuple(actual["targets"]) == data.base.pred.TARGETS
    assert tuple(actual["modes"]) == data.base.dev.MODES
    brier = ((plan["forecast"][:, 1] - actual["answers"][now]) ** 2).mean(axis=-1)
    count = (plan["queries"][:, 1] >= 0).sum(-1)
    error = plan["posterior"][:, 1].argmax(-1) != now
    per = np.stack(
        [brier + float(data.base.dev.FEE) * count, count, brier, error], axis=-1
    )
    return np.stack(
        [per[:, same].mean(axis=1) for same in (old == now, old != now)]
    ), per


def conditioned(cost, rates):
    return cost[0] * rates[:, None, None] + cost[1] * (1 - rates[:, None, None])


def metrics(cost, rates, probabilities, choices, bad_choices):
    table = conditioned(cost, rates)
    if not (
        probabilities.shape == choices.shape == bad_choices.shape
        and probabilities.shape[-1] == len(rates)
    ):
        raise ValueError("Unexpected history count")
    if not (
        (choices >= 0) & (choices < 3) & (bad_choices >= 0) & (bad_choices < 3)
    ).all():
        raise ValueError("Unexpected policy")
    hist = np.arange(len(rates))
    clean = table[hist, choices]
    return np.concatenate(
        [
            clean[..., :1],
            ((probabilities - rates) ** 2)[..., None],
            clean[..., 1:],
            table[hist, bad_choices, :1],
        ],
        axis=-1,
    ), table[:, :, 0].min(1)


def by_type(a, n):
    if a.shape[-2] != 4 * n:
        raise ValueError("Expected four equal groups")
    return a.reshape(*a.shape[:-2], 4, n, a.shape[-1])


def paired(loss, n):
    delta = loss - loss[:, 8:9]
    groups = by_type(delta[..., None], n)[..., 0]
    se = np.sqrt((groups.var(axis=-1, ddof=1) / n).sum(axis=-1)) / 4
    return delta.mean(-1), se


def decision(means, restored):
    candidate = means[:, 8]
    direct = means[:, :8].min(axis=1)
    gaps = np.stack(
        [direct - candidate, means[:, 9] - candidate, means[:, 10] - candidate], axis=-1
    )
    return gaps, (gaps >= 0.001).all(axis=1) & restored


def report():
    v = data.base.pred.locked(exp.DEST, SHA)
    assert tuple(v["arms"]) == exp.ARMS and tuple(v["seeds"]) == exp.SEEDS
    assert v["registration"] == exp.REG
    rng = np.random.default_rng(577202)
    path = data.schedule(rng, data.N)
    x = data.observe(rng, path[:, :32], data.signatures())
    np.testing.assert_array_equal(x, v["x"])
    actual = path[:, 32]
    costs, per_pair = completed_costs()
    np.testing.assert_allclose(costs[..., 0], v["policyCosts"], atol=1e-12, rtol=0)
    for p, c in (
        ("probabilities", "choices"),
        ("badProbabilities", "badChoices"),
        ("restoredProbabilities", "restoredChoices"),
    ):
        np.testing.assert_array_equal(data.select(v[p], v["policyCosts"]), v[c])

    def restored(key, corrected):
        return (
            np.max(np.abs(v[key] - v[corrected]).reshape(len(exp.SEEDS), -1), axis=1)
            <= 1e-6
        )

    verified = restored("probabilities", "restoredProbabilities") & restored(
        "states", "restoredStates"
    )
    verified &= (v["choices"] == v["restoredChoices"]).all(axis=(1, 2))
    verified &= (
        np.abs(v["badProbabilities"][:, 8] - v["probabilities"][:, 8]) > 1e-6
    ).any(axis=1)
    obs, ideal = metrics(
        costs, actual, v["probabilities"], v["choices"], v["badChoices"]
    )
    groups = by_type(obs, data.N).mean(-2)
    means = groups.mean(-2)
    gain, se = paired(obs[..., 0], data.N)
    gaps, passed = decision(means[..., 0], verified)
    np.testing.assert_allclose(
        gain, means[:, :, 0] - means[:, 8:9, 0], atol=1e-12, rtol=0
    )
    return (
        {
            "run": 5773,
            "registration": exp.REG,
            "predictionLock": LOCK,
            "predictionHash": SHA,
            "arms": exp.ARMS,
            "columns": COLS,
            "seeds": exp.SEEDS,
            "families": data.FAMILIES,
            "ideal": float(ideal.mean()),
            "idealFamily": ideal.reshape(4, -1).mean(-1).tolist(),
            "overall": means.tolist(),
            "gain": gain.tolist(),
            "pairedSE": se.tolist(),
            "gaps": gaps.tolist(),
            "pass": passed.tolist(),
            "verified": verified.tolist(),
            "forecastPass": (gain[:, 1] >= 0.001).tolist(),
            "axes": "overall=seed,arm,column; byFamily=seed,arm,family,column; gain=control loss minus relation loss; gaps=seed,[best direct,plain,off]; obs=seed,arm,history,column; perPair=policy,pair,[loss,probes,output Brier,cause error]",
        },
        {
            "obs": obs,
            "rates": actual,
            "path": path,
            "ideal": ideal,
            "means": means,
            "byFamily": groups,
            "gain": gain,
            "pairedSE": se,
            "gaps": gaps,
            "perPair": per_pair,
            "costs": costs,
            "verified": verified,
            "passed": passed,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
