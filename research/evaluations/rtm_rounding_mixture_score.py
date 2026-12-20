"""R5780. Score locked latent hypotheses after a change of the history distribution."""

import numpy as np
import rtm_rounding_mixture as m
from rtm_carry_online_budget_confirmation_source_frontier import store_results

LOCK = "bc1059929c758397f5d169f71622c18a8f18d915"
HASH = "95cfcf19a069ff7e432eef2f687e6be6dbc05492fc7425b944dcd3ac6aa65e07"
DEST = m.DEST.with_name("rtm-autoresearch-5780-rounding-mixture-score.json")
KEYS = (
    "run",
    "registration",
    "predictionLock",
    "predictionHash",
    "arms",
    "columns",
    "seeds",
    "families",
)


def open_rates(x):
    rng = np.random.default_rng(577902)
    path = m.new_schedule(rng, m.N)
    raw = m.data.observe(rng, path[:, :32], m.data.signatures())
    order = rng.permutation(len(raw))
    np.testing.assert_array_equal(raw[order], x)
    return path, order


def restore_order(obs, order):
    if not np.array_equal(np.sort(order), np.arange(obs.shape[-2])):
        raise ValueError("History mapping must be one-to-one")
    return obs[..., np.argsort(order), :]


def gate(gain, changed, restored):
    return (gain[:, 1:] >= 0.001).all(axis=1) & changed & restored


def report():
    v = m.data.base.pred.locked(m.DEST, HASH)
    assert (
        tuple(v["arms"]) == m.ARMS
        and v["registration"] == m.REG
        and tuple(v["seeds"]) == m.SEEDS
    )
    for p, c in (
        ("probabilities", "choices"),
        ("badProbabilities", "badChoices"),
        ("restoredProbabilities", "restoredChoices"),
    ):
        np.testing.assert_array_equal(v[c], m.data.select(v[p], v["policyCosts"]))
    restored = (v["choices"] == v["restoredChoices"]).all(axis=(1, 2))
    for first, second in (
        ("probabilities", "restoredProbabilities"),
        ("posterior", "restoredPosterior"),
    ):
        restored &= np.max(np.abs(v[first] - v[second]), axis=(1, 2)) <= 1e-8
    changed = (
        np.abs(v["probabilities"][:, 0] - v["badProbabilities"][:, 0]) > 1e-8
    ).any(-1)
    path, order = open_rates(v["x"])
    costs, _ = m.score.completed_costs()
    np.testing.assert_allclose(costs[..., 0], v["policyCosts"], atol=1e-12, rtol=0)
    obs, ideal = m.score.metrics(
        costs, path[order, 32], v["probabilities"], v["choices"], v["badChoices"]
    )
    obs = restore_order(obs, order)
    family = m.score.by_type(obs, m.N).mean(axis=-2)
    means = family.mean(axis=-2)
    diff = m.score.by_type(obs[:, :, :, 0:1] - obs[:, 0:1, :, 0:1], m.N)[..., 0]
    gain = diff.mean(axis=(2, 3))
    se = np.sqrt(diff.var(axis=-1, ddof=1).sum(-1) / m.N) / 4
    passed = gate(gain, changed, restored)
    hmm = m.ARMS.index("hmm")
    return (
        {
            "run": 5780,
            "registration": m.REG,
            "predictionLock": LOCK,
            "predictionHash": HASH,
            "arms": m.ARMS,
            "seeds": m.SEEDS,
            "families": m.data.FAMILIES,
            "columns": m.score.COLS,
            "means": means.tolist(),
            "gain": gain.tolist(),
            "pairedSE": se.tolist(),
            "passed": passed.tolist(),
            "prediction": (gain[:, hmm] >= 0.001).tolist(),
            "ideal": float(ideal.mean()),
            "restored": restored.tolist(),
            "axes": "obs=seed,arm,unshuffled history,column; path=unshuffled history,time; order maps shuffled to original history; gain=control minus joint loss",
        },
        {
            "path": path,
            "order": order,
            "obs": obs,
            "means": means,
            "byFamily": family,
            "gain": gain,
            "pairedSE": se,
            "ideal": ideal[np.argsort(order)],
            "restored": restored,
            "passed": passed,
            "costs": costs,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
