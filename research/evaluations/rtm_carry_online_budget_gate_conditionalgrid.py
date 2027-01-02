"""R5138. Explore trust before the next observation using only two observable flags."""

import json
from itertools import product

import numpy as np
import rtm_carry_online_budget_gate_damping as prior
import torch

trial, forecast, seal = prior.trial, prior.forecast, prior.seal
REG = "47adfcb8b67315a5ccfc67fd58706117e7f7aa9c"
LOCK = "d5cc63e4b4c6f25b9a908f269c046b28841fcf99e6df17d072ab1047d2977c44"
SOURCE = forecast.ROOT / "rtm-autoresearch-5137-gate-damping.json"
TOL = 1e-14


def groups(doc, prob):
    due = doc["steps"][:, 5] + 2
    h, f = np.indices((256, 9))
    hit = (doc["flips"] & 32) != 0
    live = due[h] < 64
    # Late arrivals have zero contribution, even if their dummy bin changes.
    p = prob[h, f, np.minimum(due[h], 63)]
    actual = np.where(hit, p, 1 - p)
    assert ((actual[live] > 0) & (actual[live] < 1)).all()
    return np.where(live, 2 * hit + (actual < 0.5), -1)


def evaluate(i, doc, labels, record):
    y, masks = labels
    prob, _ = forecast.inputs(i, doc)
    weights = forecast.coefficients(i)
    values = forecast.duration.verify(i)
    rows = {}
    hashes = []
    counts = []
    for t, schedule in enumerate(forecast.SCHEDULES):
        p = doc["one"][t]
        error = y[:, None] - p
        codes = groups(doc, prob[t])
        counts.append(np.bincount(codes[codes >= 0], minlength=4).tolist())
        terms = np.zeros((2, 5, 256, 9, 64))
        for step in forecast.changes(doc, t, prob[t], values, weights):
            hashes.append(forecast.raw.digest(p + step))
            assert hashes[-1] == record["hashes"][len(hashes) - 1]
            wait, now = [
                np.stack(
                    [
                        step[a, forecast.METHODS.index(pair[k])]
                        for a, *pair in prior.PAIRS
                    ]
                )
                for k in (0, 1)
            ]
            d = now - wait
            assert not d[:, codes < 0].any() and not (d * wait).any()
            terms[0] += 2 * (error - wait) * d / 5
            terms[1] += d * d / 5
        totals = np.stack(
            [
                (terms * ((codes == b) * doc["prob"][t])[:, :, None]).sum(-2)
                for b in range(4)
            ],
            axis=2,
        )
        assert totals.shape == (2, 5, 4, 256, 64)
        for j, env in enumerate(trial.score.ENVS):
            sl = slice(j * 128, (j + 1) * 128)
            for part, mask in masks.items():
                rows[f"{env}/{schedule}/{part}"] = totals[:, :, :, sl][
                    :, :, :, mask[sl]
                ].mean(-1)
    assert len(hashes) == 10 and hashes == record["hashes"] and len(rows) == 24
    return rows, counts


def grid_search(coeff, prior_poly, main, ref):
    scale = np.array(list(product(range(17), repeat=4)), dtype=float) / 16
    assert scale.shape == (83521, 4)
    start = prior_poly[:, 0]
    linear, quadratic = coeff.transpose(1, 0, 2)
    assert quadratic.min() >= 0
    gain = start + scale @ linear.T - (scale**2) @ quadratic.T
    np.testing.assert_allclose(gain[0], start, rtol=0, atol=1e-12)
    np.testing.assert_allclose(gain[-1], prior_poly @ [1, 1, -1], rtol=0, atol=1e-12)
    avg = gain[:, main].mean(1)
    minimum = gain[:, ~main].min(1)
    ok = minimum >= ref["targetFloor"] - TOL
    meets = avg >= ref["targetMean"] - TOL
    best = None
    if ok.any():
        i = int(np.argmax(np.where(ok, avg, -np.inf)))
        best = {
            "scale": scale[i].tolist(),
            "mean": float(avg[i]),
            "floor": float(minimum[i]),
            "rows": gain[i].tolist(),
        }
    return {
        "floorCount": int(ok.sum()),
        "both": int((ok & meets).sum()),
        "noLoss": int((minimum >= -TOL).sum()),
        "best": best,
        "immediateMean": float(avg[-1]),
        "immediateFloor": float(minimum[-1]),
        "coefficients": coeff.tolist(),
    }


def report():
    assert seal.sha(SOURCE) == LOCK
    ref = json.loads(SOURCE.read_text())
    assert seal.sha(prior.strength.SOURCE) == ref["source"] == prior.LOCK
    base = json.loads(prior.strength.SOURCE.read_text())
    items, key, docs = seal.load()
    assert base["seal"] == key
    with trial.trial_context():
        head, sources, labels = trial.prior.outcomes(items, key)
    assert (
        head == base["publication"]
        and {str(k): v for k, v in sources.items()} == base["sources"]
    )
    records = json.loads(seal.SEAL.read_text())["predictions"]
    panels, counts = zip(
        *(
            evaluate(i, *args)
            for i, args in enumerate(zip(docs, labels, records, strict=True))
        ),
        strict=True,
    )
    keys = ref["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    coeff = np.mean([[p[k] for k in keys] for p in panels], axis=0)
    assert coeff.shape == (24, 2, 5, 4)
    results = {}
    errors = []
    for j, name in enumerate(prior.NAMES):
        poly = np.array(ref["results"][name]["coefficients"])
        errors.append(float(np.max(abs(coeff[:, :, j].sum(-1) - poly[:, 1:]))))
        results[name] = grid_search(coeff[:, :, j], poly, main, ref)
    assert max(errors) < 1e-12
    assert results["odds"]["both"] >= 1
    for x, y in (("immediateMean", "targetMean"), ("immediateFloor", "targetFloor")):
        assert abs(results["odds"][x] - ref[y]) < TOL
    return {
        "run": 5138,
        "registration": REG,
        "source": LOCK,
        "keys": keys,
        "maxError": max(errors),
        "order": [
            "cleanExpected",
            "cleanSurprising",
            "faultExpected",
            "faultSurprising",
        ],
        "pathCounts": counts,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
