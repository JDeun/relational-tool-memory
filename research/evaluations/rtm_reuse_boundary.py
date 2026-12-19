"""R777. Estimate source prevalence required for a skeptical policy to beat ignoring."""

import json

import numpy as np
import rtm_reinstatement as reuse
import torch

from rtm_model.revision_evidence import digest


def minimum(gains, target):
    a, b = gains.T
    answer = np.full(len(a), np.inf)
    answer[b >= target] = 0.0
    ok = (b < target) & (a >= target)
    answer[ok] = (target - b[ok]) / (a[ok] - b[ok])
    return answer


def study(records, labels, ref):
    a, c, _, r = np.moveaxis(records, -1, 0)
    pred = c + reuse.posterior(r) * (a - c)
    diff = ((c - labels[:, None, :]) ** 2 - (pred - labels[:, None, :]) ** 2).mean(2)
    assert diff.shape == (32, 2)
    idx = np.arange(32).reshape(2, 2, 8)
    draw = np.random.default_rng(77701).integers(0, 2, (10000, 2, 2, 8))
    panel = idx[np.arange(2)[None, :, None, None], draw, np.arange(8)].reshape(10000, 32)
    gains = np.vstack([diff.mean(0), diff[panel].mean(1)])
    for name, mix in (("matched", 0.1), ("shift", 0.5)):
        assert abs(gains[0] @ [mix, 1 - mix] - ref[name]["gain"]) < 1e-12
    result = {}
    for name, target in (("breakEven", 0.0), ("useful", 0.0005)):
        values = minimum(gains, target)
        upper = np.quantile(values[1:], 0.95, method="inverted_cdf")
        result[name] = {
            "point": float(values[0]) if np.isfinite(values[0]) else None,
            "upper95": float(upper) if np.isfinite(upper) else None,
            "unreachable": int(np.isinf(values[1:]).sum()),
            "atMostHalf": int((values[1:] <= 0.5).sum()),
            "nonIncreasing": int((gains[1:, 0] <= gains[1:, 1]).sum()),
        }
    return result | {"pass": bool(upper <= 0.5)}


def main():
    torch.set_num_threads(1)
    root = reuse.orders.ROOT
    ref = json.loads((root / "rtm-autoresearch-776-reinstatement.json").read_bytes())
    old = reuse.b.fresh.read(root / "rtm-autoresearch-747-budget-evidence.json.gz")
    assert digest(old["sealed"]) == old["seal"] == ref["747"]["seal"]
    result = study(np.asarray(reuse.pop.regions.paths(old["sealed"]["data"])), reuse.pop.observed(old), ref["747"])
    records, labels, source = reuse.orders.read()
    assert source["seal"] == ref["756"]["seal"]
    new = study(records, labels, ref["756"])
    reuse.b.decoder.print_report(
        {
            "run": 777,
            "newTargets": 0,
            "draws": 10000,
            "747": result,
            "756": new,
            "advance": result["pass"] and new["pass"],
        }
    )


if __name__ == "__main__":
    main()
