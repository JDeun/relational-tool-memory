"""R5653. Separate the class prior from shifted reply rates using grouped repeats."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_prevalence as old
import rtm_carry_online_budget_confirmation_source_prior_score as score
import rtm_carry_online_budget_confirmation_source_repeat_prior as fit

check, source = old.check, old.source
REG = "cb24f5f5cca550a1ffc635a0723ee71734911d60"
LOCK = "2008ebac99c94123f18b34a22b27b19182357cf18ff8ac3f6d7ea12b1049fd69"
DEST = check.ROOT / "rtm-autoresearch-5653-confirmation-source-groups.json"
RAW = DEST.with_suffix(".npz")
LENGTHS = (1, 64, 256)


def sample(length, actual):
    hist = np.empty((3, 4, 4, 64, length + 1), np.int32)
    for j, a, b, r in np.ndindex(3, 4, 4, 64):
        hist[j, a, b, r] = fit.sample(old.PRIORS[j], actual[b], j, a, b, r, length)
    np.testing.assert_array_equal(hist.sum(-1) * length, old.SIZE)
    return hist


def evaluate(params, actual, cost):
    result = np.empty_like(params)
    for j, b in np.ndindex(3, 4):
        p = params[j, :, :, b]
        result[j, :, :, b] = score.evaluate(
            p[..., 0], p[..., 1:], old.PRIORS[j], actual[b], cost
        )
    return result


def summarize(params, scores):
    if (
        params.shape != (3, 3, 4, 4, 64, 3, 3)
        or scores.shape != params.shape
        or not np.isfinite(params).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "Expected priors, fitted seeds, cells, repeats, lengths and fields"
        )
    means = scores.mean((2, 3))
    delta = means[..., :2, :2] - means[..., 2:3, :2]
    flags = (delta >= 0.0001).all(-1)
    counts = flags.sum(2)
    pi = np.array(old.PRIORS)
    floor = pi * (1 - pi)
    bias = params[..., 0] - pi[:, None, None, None, None, None]
    mse = (bias**2).mean((1, 2, 3, 4))
    average = means.mean((1, 2))
    np.testing.assert_allclose(
        average[..., 0], floor[:, None] + mse, atol=1e-12, rtol=0
    )
    doc = {
        "counts": counts.tolist(),
        "better": bool((counts[..., 0] >= 60).all()),
        "betterThan64": bool((counts[..., 1] >= 60).all()),
        "floor": floor.tolist(),
        "mean": average.tolist(),
        "meanPrior": params[..., 0].mean((1, 2, 3, 4)).tolist(),
        "rmse": np.sqrt(mse).tolist(),
        "excess": mse.tolist(),
        "byRate": scores.mean((1, 2, 4)).tolist(),
    }
    return doc, flags


def report():
    old.prev.verify(old.DEST, LOCK)
    with np.load(old.RAW) as f:
        actual, rates = f["actual"], f["fitted"]
        recorded, baseline = f["frequencyP"], f["frequency"]
        draws = f["draws"]
    cost = json.loads(old.DEST.read_text())["cost"]
    raw = {"actual": actual, "fitted": rates, "hist1": draws.sum(-2)}
    params = np.empty((*recorded.shape, 3, 3))
    params[..., 0, 0] = recorded
    params[..., 0, 1:] = rates[None, :, None, None, None, :]
    for k, length in enumerate(LENGTHS[1:], 1):
        hist = sample(length, actual)
        raw[f"hist{length}"] = hist
        for i, q in enumerate(rates):
            params[:, i, :, :, :, k, :] = fit.estimate(hist, q)
    scores = evaluate(params, actual, cost)
    np.testing.assert_allclose(scores[..., 0, :], baseline, rtol=0, atol=1e-12)
    doc, flags = summarize(params, scores)
    raw.update(scores=scores, estimates=params, flags=flags)
    doc.update(
        run=5653,
        registration=REG,
        source=LOCK,
        priors=old.PRIORS,
        lengths=LENGTHS,
        fields=score.FIELDS,
        fit=fit.FIELDS,
        size=old.SIZE,
        cost=cost,
        archiveCost=cost * old.SIZE,
        axes={
            "scores": "prevalence seed family rate repeat length field",
            "estimates": "prevalence seed family rate repeat length fit",
            "hist": "prevalence family rate repeat numberOfOnes",
            "flags": "prevalence seed repeat (vs1,vs64)",
            "counts": "prevalence seed (vs1,vs64)",
            "mean": "prevalence length field",
            "byRate": "prevalence rate length field",
            "rmse": "prevalence length",
            "excess": "prevalence length",
            "meanPrior": "prevalence length",
        },
    )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(), DEST, ("run", "registration", "priors", "lengths", "fields", "fit")
    )
