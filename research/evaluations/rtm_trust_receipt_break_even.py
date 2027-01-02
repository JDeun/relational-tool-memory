"""R1812. Compare assumed and actual delivery noise on fixed paired forecasts."""

import json

import numpy as np
import rtm_trust_receipt_holdout_trial as test
import torch

seal, score = test.seal, test.score
data, tool = score.data, score.tool
DEV = "b11be82f59fa5f310610d554b78a69e6a3e0da6058e8484d6f47635b4d85a040"


def interval(gains, margin=0.0, strict=True):
    """Intersection of affine half-lines with the noise range [0, 0.5]."""
    lo, hi = 0.0, 0.5
    left = right = True
    for g0, g1 in gains:
        slope = g1 - g0
        if slope == 0:
            if g0 < margin or (strict and g0 == margin):
                return None
            continue
        cross = float((margin - g0) / slope)
        if slope > 0 and cross >= lo:
            lo, left = cross, not strict
        if slope < 0 and cross <= hi:
            hi, right = cross, not strict
    if lo > hi or (lo == hi and not (left and right)):
        return None
    return {"lower": lo, "upper": hi, "includeLower": left, "includeUpper": right}


def contrasts(costs):
    c = costs["internal"]
    return {
        "useOverOmit": [costs["base_omit"] - costs["base_use"]],
        "internalOverQ": [costs["base_weight"] - c],
        "internalOverThree": [
            costs[k] - c for k in ("base_weight", "base_use", "base_omit")
        ],
        "internalOverAll": [v - c for k, v in costs.items() if k != "internal"],
    }


def regions(rows):
    return {
        k: interval(
            [g for row in rows for g in row[k]],
            0.0005 if k == "internalOverAll" else 0.0,
            k != "internalOverAll",
        )
        for k in rows[0]
    }


def analyze(pred, y, matched, reference):
    assert pred.shape == (3, len(score.NAMES), 2, 256, 7) and y.shape == (256, 7)
    result = {}
    for e, forecasts in zip(tool.RATES, pred, strict=True):
        record = {}
        for flag, metric in ((True, "brier"), (False, "mismatchBrier")):
            both = []
            views = {}
            for phase, start in (("usual", 0), ("shifted", 128)):
                idx = np.flatnonzero(matched[start : start + 128] == flag) + start
                assert len(idx) == 64
                costs = {
                    k: ((p[:, idx] - y[idx]) ** 2).mean((1, 2))
                    for k, p in zip(score.NAMES, forecasts, strict=True)
                }
                ref = reference[phase][str(e)]["rows"]
                for k, (a, b) in costs.items():
                    assert abs((1 - e) * a + e * b - ref[k][metric]) <= 1e-12
                d = contrasts(costs)
                both.append(d)
                views[phase] = {
                    "deliveryCosts": {k: v.tolist() for k, v in costs.items()},
                    "regions": regions([d]),
                }
            record["matched" if flag else "mismatch"] = {**views, "both": regions(both)}
        result[str(e)] = record
    return result


def report():
    path = data.root / "rtm-autoresearch-1800-objective.json"
    assert seal.sha(path) == DEV and seal.sha(score.trial.PATH) == seal.frozen.LOCK
    assert (
        seal.sha(data.PATH) == score.trial.head.LOCK
        and seal.sha(tool.PATH) == score.transfer.LOCK
    )
    dev = json.loads(path.read_text())["panels"]
    results = {}
    with (
        np.load(data.PATH, allow_pickle=False) as f,
        np.load(tool.PATH, allow_pickle=False) as b,
        np.load(score.trial.PATH, allow_pickle=False) as cur,
    ):
        for name in tool.KEYS:
            y, m = score.source.targets(name, f)
            ref = {k: dev[name + "_" + k] for k in ("usual", "shifted")}
            results[name] = analyze(
                np.concatenate([b[name], cur[name]], axis=1), y, m, ref
            )
    items, key, steps, p, _ = seal.load()
    path = data.root / "rtm-autoresearch-1810-holdout.json"
    fresh = json.loads(path.read_text())
    assert fresh["seal"] == key
    ys = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == fresh["source"][str(v)]["sha256"]
        ys.append(test.decode(item, data.b.fresh.read(path), key)[0])
    m = np.array([item["matched"] for item in items], dtype=bool).ravel()
    y = np.take_along_axis(np.concatenate(ys), steps, axis=1)
    results["fresh"] = analyze(p, y, m, fresh["panels"])
    return {"run": 1812, "newTargets": 0, "dev": DEV, "seal": key, "results": results}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
