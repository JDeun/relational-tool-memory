"""R4921–4936. Does evidence arriving after the request corroborate the reply?"""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_odds_replay as replay
import torch

REG = "6858a156871e466ab2b8c1f7b3fe52c08d29a232"
old, strict = replay.old, replay.f
SEEDS = (493601, 493602)
BASE = old.METHODS
METHODS = (
    *old.METHODS[:8],
    "oddsInternal",
    "oddsDirect",
    "oddsOff",
    "oddsF",
    "request",
    "reverse",
    "unscaled",
)


def gate(a, b):
    assert a.min() > 0 and a.max() < 1 and b.min() > 0 and b.max() < 1
    request = old.odds.odds(a)
    ratio = (b * (1 - a)) / (a * (1 - b))
    reduced = request * np.minimum(1, ratio)
    reverse = request * np.minimum(1, 1 / ratio)
    assert reduced.min() > 0 and reduced.max() <= 1
    return reduced, request, reverse


def weights(doc, t, prob):
    u, v = doc["steps"][:, 5] + 2, doc["steps"][:, 6]
    k = np.arange(64)
    live = k >= u[:, None, None]
    hit = ((doc["flips"] >> 5) & 1).astype(bool)
    e = doc["error"][t]
    a = np.where(live, np.where(hit, e, 1 - e)[..., None], 0.5)
    b = np.full_like(a, 0.5)
    for j in range(64):
        use = np.flatnonzero((u == j) | ((v > u) & (v == j)))
        if j:
            b[..., j] = b[..., j - 1]
        p = prob[use, :, j]
        b[use, :, j] = np.where(hit[use], p, 1 - p)
    prior = strict.scales(prob, doc["flips"], u, v)[0]
    np.testing.assert_array_equal(prior, old.odds.odds(b))
    reduced, request, reverse = gate(a, b)
    # Independent log odds implementation.
    shift = np.log(b) - np.log1p(-b) - np.log(a) + np.log1p(-a)
    np.testing.assert_allclose(
        reduced, request * np.exp(np.minimum(shift, 0)), rtol=1e-13, atol=1e-15
    )
    np.testing.assert_array_equal(gate(a, a)[0], request)
    np.testing.assert_array_equal(gate(b, b)[0], prior)
    return reduced, request, reverse, prior, live


def changes(doc, t, prob):
    reduced, request, reverse, prior, live = weights(doc, t, prob)
    for seed in range(5):
        raw = strict.raw.forecasts(doc, t, seed)[:, :8] - doc["one"][t]
        delta = np.where(live, raw, 0)
        step = np.concatenate(
            [
                reduced * delta,
                prior * delta[:, [0, 1, 2, 6]],
                request * delta[:, :1],
                reverse * delta[:, :1],
                delta[:, :1],
            ],
            axis=1,
        )
        assert step.shape == (3, 15, 256, 9, 64) and not np.where(live, 0, step).any()
        yield step


def exposure(i, doc):
    prob, _ = old.inputs(i, doc)
    results = {}
    for t, s in enumerate(old.forecast.SCHEDULES):
        reduced, request, reverse, prior, live = weights(doc, t, prob[t])
        p = doc["prob"][t, ..., None]
        for j, environment in enumerate(old.ENVS):
            sl = slice(128 * j, 128 * (j + 1))

            def mass(mask, sl=sl, p=p):
                return float((mask[sl] * p[sl]).sum())

            total = mass(live)
            assert total > 0
            res = {"mass": total}
            for name, mask in [
                ("penalized", reduced < request - 1e-12),
                ("supported", reverse < request - 1e-12),
                ("changed", abs(reduced - prior) > 1e-12),
                ("unchanged", abs(reduced - prior) <= 1e-12),
            ]:
                res[name] = mass(live & mask) / total
            assert abs(res["changed"] + res["unchanged"] - 1) < 1e-14
            results[f"{environment}/{s}"] = res
    return results


def reference(source):
    result = []
    for panel in source["panels"]:
        by_key = {}
        for key, values in panel["rows"].items():
            by_key[key] = {
                "mean": {
                    name: {
                        m: row[BASE.index(m)]
                        for m in ("internal", "direct", "relationOff", "F")
                    }
                    for name, row in zip(old.ARMS, values["means"], strict=True)
                }
            }
        result.append({"rows": by_key})
    return {"panels": result}


def report():
    src = strict.ROOT / "rtm-autoresearch-4852-short-odds.json"
    assert strict.pred.sha(src) == replay.SOURCE
    source = json.loads(src.read_text())
    ref = reference(source)
    items, key, docs = old.trial.seal.load()
    head, files, labels = old.trial.outcomes(items, key)
    assert old.value.pred.sha(old.value.TRIAL) == old.value.LOCK
    origin = json.loads(old.value.TRIAL.read_text())
    assert key == origin["seal"] and head == origin["publication"]
    assert {str(k): v for k, v in files.items()} == origin["sources"]
    panels, series, stats = [], [], []
    with patch.multiple(old, changes=changes, SEEDS=SEEDS, METHODS=METHODS):
        for i, (doc, y) in enumerate(zip(docs, labels, strict=True)):
            assert source["inputs"][i] == strict.pred.sha(old.value.path(i))
            stats.append(exposure(i, doc))
            panel, values = old.evaluate(i, doc, y, ref)
            panels.append(panel)
            series.append(values)
        return {
            "run": 4936,
            "registration": REG,
            "archive": replay.SOURCE,
            "seeds": SEEDS,
            "draws": 20000,
            "candidates": old.ARMS,
            "methods": METHODS,
            "panels": panels,
            "exposure": stats,
            **old.aggregate(panels, series),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
