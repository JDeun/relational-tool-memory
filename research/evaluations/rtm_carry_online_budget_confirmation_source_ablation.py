"""R5657. Same-weight connection cut and state reset with the frozen blend rule."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_learning as study

old = study.old
LOCK = "a5f8788ccd042304efe99fcec3af1ef89a8c8ec1f6bafc9c4335f82c7ed51538"
DEST = study.check.ROOT / "rtm-autoresearch-5657-confirmation-source-ablation.json"


def compare(scores):
    if scores.shape != (3, 3, 4, 4, 64, 3, 3) or not np.isfinite(scores).all():
        raise ValueError("Expected hidden, cut and reset on paired draws")
    means = scores.mean((2, 3))
    wins = (means[..., :1, :2] < means[..., 1:, :2]).all(-1)
    return means.mean((1, 2)).tolist(), wins.sum(2).tolist(), wins


def ablate(pairs, params, laws, actual, cost, recent, p):
    index = np.empty((3, 3, 4, 4, 64, 3), np.int8)
    result = np.empty((*index.shape, 3))
    for j, i, a, b in np.ndindex(3, 3, 4, 4):
        t = (j, i, a, b)
        fitted = params[t]
        r, c = recent[i], p[i, [0, 4, 5], :, 0]
        value = old.join.strength(pairs[j, a, b], r, c, fitted)
        index[t] = np.rint(16 * value[..., 3]).astype(np.int8)
        forecasts = old.forecasts(r, c, fitted, index[t])[:, :3]
        result[t] = old.score.evaluate(
            laws[j, a, b], forecasts, fitted[:, None, 1:], actual[b], cost
        )
    return result, index


def report():
    study.validate_sources()
    study.prev.verify(study.DEST, LOCK)
    cost = json.loads(study.DEST.read_text())["cost"]
    doc = {
        "run": 5657,
        "registration": study.REG,
        "source": LOCK,
        "cost": cost,
        "arms": ("hidden", "cut", "reset"),
        "fields": old.score.FIELDS,
        "priors": study.base.PRIORS,
        "axes": {
            "scores": "prevalence seed family rate repeat arm field",
            "index": "as scores without field",
            "wins": "prevalence seed repeat control",
            "mean": "prevalence arm field",
            "counts": "prevalence seed control",
        },
    }
    raw = {}
    with (
        np.load(study.base.RAW) as x,
        np.load(old.RAW) as base,
        np.load(old.old.RAW) as hist,
        np.load(study.base.trial.RAW) as orig,
        np.load(study.RAW) as registered,
    ):
        for i, name in enumerate(study.check.MODELS):
            _, v = study.read(i)
            prefix = name + "_"
            scores, idx = ablate(
                base["pairs"],
                hist["estimates"][..., 2, :],
                x["laws"],
                x["actual"],
                cost,
                orig[prefix + "predictions"][:, 1, study.source.RESET],
                study.layout.forecasts(v),
            )
            np.testing.assert_allclose(
                scores[..., 0, :],
                registered[prefix + "scores"][..., 0, :],
                atol=1e-12,
                rtol=0,
            )
            np.testing.assert_array_equal(
                idx[..., 0], registered[prefix + "index"][..., 0]
            )
            avg, count, wins = compare(scores)
            doc[name] = {"mean": avg, "counts": count}
            raw.update(
                {
                    prefix + "scores": scores,
                    prefix + "index": idx,
                    prefix + "wins": wins,
                }
            )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    study.source.store_results(
        *report(), DEST, ("run", "registration", "arms", "fields", "priors")
    )
