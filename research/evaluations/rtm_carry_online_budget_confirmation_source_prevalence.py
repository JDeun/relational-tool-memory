"""R5652. A fixed readout and evidence rule under different class prevalence."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_expanded as old
import rtm_carry_online_budget_confirmation_source_frequency as frequency

trial, check, prev, source = old.trial, old.check, old.prev, old.source
ref = trial.ref
REG = "ef475a8be0fb12dfb97f89d936d56bc6b56723d6"
LOCK = "92bb51d7dbed1e6ebacd7647c3c15775b3e34a945a21e8c9d3219775403af17f"
DEST = check.ROOT / "rtm-autoresearch-5652-confirmation-source-prevalence.json"
RAW = DEST.with_suffix(".npz")
PATHS = (
    ((30,), (33,), (47,)),
    ((31, 37), (36, 41), (41, 47)),
    ((5,), (17,), (27,)),
    ((5, 33), (17, 40), (27, 47)),
)
RATES = ("original", "minus015", "plus015", "wider")
PRIORS = (0.5, 0.2, 0.8)
SIZE = 32768
REPEATS = 64
GATES = ("improved", "safe", "transfer", "unique")
ARMS = source.ARMS
FIELDS = prev.score.FIELDS


def make_laws(q):
    paths = {p for group in PATHS for p in group}
    seen = set(old.heads.train.PATHS) | {
        p for group in (*trial.PATHS, *ref.twins.PATHS) for p in group
    }
    if len(paths) != 12 or paths & seen:
        raise ValueError("Unexpected overlap")
    actual = np.stack([q, q - 0.015, q + 0.015, q.mean() + 1.25 * (q - q.mean())])
    grid = ref.split.grid()
    idx = ref.merged(grid)
    balanced = np.stack(
        [
            [
                ref.reduce(ref.split.distribution(grid, r, p, np.full(3, 1 / 3)), idx)
                for r in actual
            ]
            for p in PATHS
        ]
    )
    weights = np.stack([[1 - p, p] for p in PRIORS])
    laws = balanced[None] * 2 * weights[:, None, None, None, None, :]
    np.testing.assert_allclose(
        laws.sum((3, 4)),
        np.broadcast_to(weights[:, None, None, :], (3, 4, 4, 2)),
        atol=1e-12,
        rtol=0,
    )
    return laws, actual


def sample(laws, actual):
    draws = np.empty((3, 4, 4, REPEATS, 2673, 2), np.int32)
    for j, a, b in np.ndindex(3, 4, 4):
        prob = laws[j, a, b].sum(1) @ np.stack([1 - actual[b], actual[b]], axis=1)
        for r in range(REPEATS):
            rng = np.random.default_rng(np.random.SeedSequence([5652, j, a, b, r]))
            draws[j, a, b, r] = rng.multinomial(SIZE, prob.ravel()).reshape(2673, 2)
    np.testing.assert_array_equal(draws.sum((-1, -2)), SIZE)
    return draws


def prior_only(draws, fitted, actual, cost):
    predictions = np.empty((3, 3, 4, 4, 64))
    scores = np.empty((*predictions.shape, 3))
    for j, i, a, b in np.ndindex(3, 3, 4, 4):
        predictions[j, i, a, b], scores[j, i, a, b] = frequency.evaluate(
            draws[j, a, b], PRIORS[j], fitted[i], actual[b], cost
        )
    return predictions, scores


def qualify(scores, recent, ignore, freq):
    if (
        scores.shape != (3, 3, 4, 4, 64, 7, 3)
        or recent.shape != (3, 3, 4, 4, 3)
        or ignore.shape != recent.shape
        or freq.shape != scores.shape[:-2] + (3,)
        or not all(np.isfinite(z).all() for z in (scores, recent, ignore, freq))
    ):
        raise ValueError("Invalid matched panel")
    mean = scores.mean((2, 3))
    fmean = freq.mean((2, 3))
    delta = recent.mean((2, 3))[:, :, None, None, :2] - mean[..., :2]
    excess = (scores[..., :2] - ignore[:, :, :, :, None, None, :2]).max((2, 3))
    improve = (delta >= 0.0001).all(-1)
    safe = (excess <= 0.001).all(-1)
    both = improve & safe
    ctrl = (mean[:, :, :, 0:1, :2] < mean[:, :, :, 1:, :2]).all(-1)
    prior = (mean[:, :, :, 0, :2] < fmean[..., :2]).all(-1)
    unique = both[:, :, :, 0] & ctrl.all(-1) & prior
    flags = np.stack([improve[..., 0], safe[..., 0], both[..., 0], unique], axis=-1)
    counts = flags.sum(2)
    doc = {
        "counts": counts.tolist(),
        "transfer": bool((counts[:, :, 2] >= 60).all()),
        "unique": bool((counts[:, :, 3] >= 60).all()),
        "bothByArm": both.sum(2).tolist(),
        "priorWins": prior.sum(2).tolist(),
        "controlWins": ctrl.sum(2).tolist(),
        "mean": mean.mean((1, 2)).tolist(),
        "recent": recent.mean((1, 2, 3)).tolist(),
        "ignore": ignore.mean((1, 2, 3)).tolist(),
        "frequency": fmean.mean((1, 2)).tolist(),
        "maxExcess": excess.max((1, 2)).tolist(),
    }
    return doc, {
        "flags": flags,
        "both": both,
        "maxHarm": excess,
        "saved": delta,
        "mean": mean,
        "beatFrequency": prior,
        "beatControls": ctrl,
    }


def evaluate(laws, draws, recent, predictions, fitted, actual, cost, freq):
    est = np.empty((3, 3, 4, 4, 64, 7, 5))
    idx = np.empty(est.shape[:-1], np.int8)
    panel = np.empty((*idx.shape, 3))
    rmat = np.empty((3, 3, 4, 4, 3))
    ignore = np.empty_like(rmat)
    # Only the draw, the stored forecasts and the fitted rates are used for selection.
    for j, i, a, b in np.ndindex(3, 3, 4, 4):
        x = (j, i, a, b)
        est[x] = old.old.centered.estimate(
            draws[j, a, b], recent[i], predictions[i], fitted[i]
        )
        idx[x] = np.rint(16 * est[x][..., 3]).astype(np.int8)
        law = laws[j, a, b]
        grid, _ = source.front.evaluate(
            law, recent[i], predictions[i], fitted[i], actual[b], cost
        )
        panel[x] = grid[np.arange(7), idx[x]]
        rmat[x] = grid[0, 0]
        ignore[x] = prev.score.evaluate(
            law, np.full(2673, 0.5), fitted[i], actual[b], cost, 1.0
        )
    d, v = qualify(panel, rmat, ignore, freq)
    d["strength"] = (idx.mean((1, 2, 3, 4)) / 16).tolist()
    d["zero"] = (idx == 0).mean((1, 2, 3, 4)).tolist()
    v.update(scores=panel, estimates=est, index=idx, recent=rmat, ignore=ignore)
    return d, v


def report():
    old.old.verify()
    prev.verify(old.DEST, LOCK)
    prev.verify(old.old.DEST, old.LOCK)
    _, data = check.load(0)
    cost = float(data["cost"])
    laws, actual = make_laws(data["q"])
    draws = sample(laws, actual)
    doc = {
        "run": 5652,
        "source": LOCK,
        "registration": REG,
        "paths": PATHS,
        "priors": PRIORS,
        "families": trial.FAMILIES,
        "rates": RATES,
        "actual": actual.tolist(),
        "arms": ARMS,
        "gates": GATES,
        "fields": FIELDS,
        "fit": old.old.centered.FIELDS,
        "cost": cost,
        "archiveCostPerCell": cost * SIZE,
        "size": SIZE,
        "repeats": REPEATS,
        "axes": {
            "draws": "prevalence family rate repeat row bit",
            "laws": "prevalence family rate row path class",
            "frequencyP": "prevalence seed family rate repeat",
            "frequency": "frequencyP axes plus field",
            "scores": "prevalence seed family rate repeat arm field",
            "estimates": "prevalence seed family rate repeat arm fit",
            "index": "prevalence seed family rate repeat arm, divide by 16 for used strength",
            "flags": "prevalence seed repeat gate",
            "counts": "prevalence seed gate",
            "bothByArm": "prevalence seed arm",
            "mean": "prevalence arm field, NPZ with seed and repeat after prevalence",
            "recent": "prevalence field, NPZ with seed family rate before field",
            "saved": "prevalence seed repeat arm loss, recent minus candidate",
            "maxHarm": "prevalence seed repeat arm loss, maximal harm vs ignore",
        },
    }
    with np.load(trial.RAW) as base, np.load(old.RAW) as current:
        np.testing.assert_array_equal(current["arms"], ARMS)
        fitted = base["fitted"]
        freq_p, freq = prior_only(draws, fitted, actual, cost)
        raw = {
            "draws": draws,
            "actual": actual,
            "laws": laws,
            "fitted": fitted,
            "frequencyP": freq_p,
            "frequency": freq,
        }
        for name in check.MODELS:
            key = name + "_predictions"
            d, v = evaluate(
                laws,
                draws,
                base[key][:, 1, source.RESET],
                current[key],
                fitted,
                actual,
                cost,
                freq,
            )
            doc[name] = d
            raw.update({name + "_" + k: value for k, value in v.items()})
    np.testing.assert_allclose(
        raw["qwen_ignore"], raw["gemma_ignore"], atol=1e-12, rtol=0
    )
    for key in ("transfer", "unique"):
        doc[key] = all(doc[n][key] for n in check.MODELS)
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
            "priors",
            "arms",
            "fields",
            "gates",
            "families",
            "rates",
            "fit",
        ),
    )
