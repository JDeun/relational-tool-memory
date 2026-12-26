"""R5654. Merge grouped prevalence estimates with frozen recurrent readouts."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_group_join as join
import rtm_carry_online_budget_confirmation_source_groups as old
import rtm_carry_online_budget_confirmation_source_mixed_score as score

base = old.old
prev, source, check = base.prev, base.source, base.check
REG = "8e1410186390a00a083cc1f53bce8e31d2cd8b89"
LOCK = "c97acf35533050e5963d312186e3a6b15d25ef436fe5cd2a72e10f33f67c02a0"
DEST = check.ROOT / "rtm-autoresearch-5654-confirmation-source-adjusted.json"
RAW = DEST.with_suffix(".npz")
GATES = ("beatsRecent", "beatsPrevalence", "safe", "transfer", "unique")


def match(hist, laws, actual):
    pairs = np.empty((3, 4, 4, 64, 128, 2), np.int32)
    for j, a, b, r in np.ndindex(3, 4, 4, 64):
        x = join.pair(hist[j, a, b, r], laws[j, a, b], actual[b], j, a, b, r)
        np.testing.assert_array_equal(
            np.bincount(x[:, 1], minlength=257), hist[j, a, b, r]
        )
        pairs[j, a, b, r] = x
    return pairs


def forecasts(recent, candidates, params, index):
    pi = params[:, 0, None]
    r = score.adjust(recent, pi)
    p = score.adjust(candidates, pi[:, None])
    w = index[..., None] / 16
    mix = (1 - w) * r[:, None] + w * p
    return np.concatenate([mix, r[:, None]], axis=1)


def compare(scores, prior, original):
    if (
        scores.shape != (3, 3, 4, 4, 64, 8, 3)
        or prior.shape != scores.shape[:-2] + (3,)
        or original.shape != scores.shape[:-2] + (7, 3)
        or not all(np.isfinite(x).all() for x in (scores, prior, original))
    ):
        raise ValueError("Unpaired population scores")
    mean = scores.mean((2, 3))
    current = mean[..., :7, :2]
    vs_recent = mean[..., 7:8, :2] - current
    vs_prior = prior.mean((2, 3))[..., None, :2] - current
    vs_old = original.mean((2, 3))[..., :2] - current
    excess = (scores[..., :7, :2] - prior[..., None, :2]).max((2, 3))
    recent = (vs_recent >= 0.0001).all(-1)
    frequency = (vs_prior >= 0.0001).all(-1)
    safe = (excess <= 0.001).all(-1)
    both = recent & frequency & safe
    wins = (current[..., :1, :] < current[..., 1:, :]).all(-1)
    unique = both[..., 0] & wins.all(-1)
    flags = np.stack(
        [recent[..., 0], frequency[..., 0], safe[..., 0], both[..., 0], unique], axis=-1
    )
    counts = flags.sum(2)
    d = {
        "counts": counts.tolist(),
        "bothByArm": both.sum(2).tolist(),
        "controlWins": wins.sum(2).tolist(),
        "transfer": bool((counts[..., 3] >= 60).all()),
        "unique": bool((counts[..., 4] >= 60).all()),
        "mean": mean.mean((1, 2)).tolist(),
        "prior": prior.mean((1, 2, 3, 4)).tolist(),
        "vsOriginal": vs_old.mean((1, 2)).tolist(),
        "worst": excess.max((1, 2)).tolist(),
    }
    return d, {
        "flags": flags,
        "mean": mean,
        "excess": excess,
        "both": both,
        "wins": wins,
        "vsOriginal": vs_old,
    }


def evaluate(pairs, params, laws, actual, cost, recent, candidates):
    estimates = np.empty((3, 3, 4, 4, 64, 7, 4))
    idx = np.empty(estimates.shape[:-1], np.int8)
    scores = np.empty((3, 3, 4, 4, 64, 8, 3))
    for j, i, a, b in np.ndindex(3, 3, 4, 4):
        pos = (j, i, a, b)
        fitted = params[pos]
        r, p = recent[i], candidates[i]
        estimates[pos] = join.strength(pairs[j, a, b], r, p, fitted)
        idx[pos] = np.rint(estimates[pos][..., 3] * 16).astype(np.int8)
        forecasts_here = forecasts(r, p, fitted, idx[pos])
        scores[pos] = score.evaluate(
            laws[j, a, b], forecasts_here, fitted[:, None, 1:], actual[b], cost
        )
        same = idx[pos] == 0
        np.testing.assert_allclose(
            scores[pos][:, :7][same],
            np.broadcast_to(scores[pos][:, 7:], (64, 7, 3))[same],
            rtol=0,
            atol=1e-12,
        )
    return scores, idx, estimates


def report():
    prev.verify(old.DEST, LOCK)
    prev.verify(base.DEST, old.LOCK)
    prev.verify(base.old.DEST, base.LOCK)
    prev.verify(base.trial.DEST, source.LOCK)
    price = json.loads(old.DEST.read_text())["cost"]
    doc = {
        "run": 5654,
        "source": LOCK,
        "registration": REG,
        "cost": price,
        "archiveCost": old.old.SIZE * price,
        "priors": base.PRIORS,
        "families": base.trial.FAMILIES,
        "rates": base.RATES,
        "fields": score.FIELDS,
        "arms": (*source.ARMS, "recent"),
        "fit": join.FIELDS,
        "gates": GATES,
        "axes": {
            "pairs": "prevalence family rate repeat history (row,k)",
            "scores": "prevalence seed family rate repeat arm field",
            "estimates": "prevalence seed family rate repeat candidate fit",
            "index": "prevalence seed family rate repeat candidate. Divide by 16 for strength",
            "mean": "prevalence arm field, NPZ adds seed and repeat after prevalence",
            "prior": "prevalence field",
            "counts": "prevalence seed gate",
            "flags": "prevalence seed repeat gate",
            "both": "prevalence seed repeat candidate",
            "wins": "prevalence seed repeat control",
            "excess": "prevalence seed repeat candidate loss",
            "vsOriginal": "R5652 minus R5654, prevalence candidate loss, NPZ adds seed and repeat after prevalence",
        },
    }
    with (
        np.load(old.RAW) as f,
        np.load(base.RAW) as test,
        np.load(base.old.RAW) as expanded,
        np.load(base.trial.RAW) as origin,
    ):
        np.testing.assert_array_equal(f["lengths"], [1, 64, 256])
        np.testing.assert_array_equal(f["actual"], test["actual"])
        np.testing.assert_array_equal(expanded["arms"], source.ARMS)
        laws, actual = test["laws"], f["actual"]
        pairs = match(f["hist256"], laws, actual)
        params, prior = f["estimates"][..., 2, :], f["scores"][..., 2, :]
        raw = {"pairs": pairs}
        for name in check.MODELS:
            k = name + "_"
            recent = origin[k + "predictions"][:, 1, source.RESET]
            forecasts_full = expanded[k + "predictions"]
            scores, idx, est = evaluate(
                pairs, params, laws, actual, price, recent, forecasts_full
            )
            d, v = compare(scores, prior, test[k + "scores"])
            d["strength"] = (idx.mean((1, 2, 3, 4)) / 16).tolist()
            d["zero"] = (idx == 0).mean((1, 2, 3, 4)).tolist()
            doc[name] = d
            raw.update(
                {
                    k + key: x
                    for key, x in {
                        **v,
                        "scores": scores,
                        "index": idx,
                        "estimates": est,
                    }.items()
                }
            )
    for k in ("transfer", "unique"):
        doc[k] = all(doc[name][k] for name in check.MODELS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "priors",
            "gates",
            "arms",
            "rates",
            "families",
            "fields",
            "fit",
        ),
    )
