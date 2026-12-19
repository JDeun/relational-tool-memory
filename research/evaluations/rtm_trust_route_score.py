"""R1311. Ex-post upper bounds for choosing among fixed 7+1 routes."""

import argparse
import json

import numpy as np
import rtm_trust_route_bound as route
import torch

b, plan = route.b, route.plan


def best(cost, allowed, benchmark):
    assert cost.ndim == 3 and cost.shape[1] == 2
    n, _, m = cost.shape
    assert allowed.shape == (n, m, m) and allowed.diagonal(axis1=1, axis2=2).all()
    alone = cost.min(2).mean(1)
    common = cost.mean(1).min(1)
    joint = (cost[:, 0, :, None] + cost[:, 1, None, :]) / 2
    valid = np.where(allowed, joint, np.inf).reshape(n, -1)
    choices = valid.argmin(1)
    value = valid.min(1)
    fixed = cost.mean((0, 1)).min()
    assert np.all(alone <= value + 1e-12) and np.all(value <= common + 1e-12)
    assert common.mean() <= fixed + 1e-12
    assert abs(joint.min((1, 2)).mean() - alone.mean()) < 1e-12
    assert abs(joint.diagonal(axis1=1, axis2=2).min(1).mean() - common.mean()) < 1e-12
    scores = {
        "free": float(alone.mean()),
        "causal": float(value.mean()),
        "same": float(common.mean()),
        "fixed": float(fixed),
    }
    return {
        "loss": scores,
        "vsBest": {k: benchmark - v for k, v in scores.items()},
        "vsFixed": {k: float(fixed - v) for k, v in scores.items()},
        "room": bool(benchmark - value.mean() >= 0.0005),
        "allow": int(allowed.sum()),
        "splitMatters": int((value < common - 1e-12).sum()),
        "causalityMatters": int((alone < value - 1e-12).sum()),
        "choices": np.stack(divmod(choices, m), axis=-1).tolist(),
        "pairCosts": value.tolist(),
    }


def report(key):
    raw = b.fresh.read(route.PATH)
    doc = b.fresh.read(route.study.PATH)
    previous = json.loads(
        (
            route.study.reserve.win.root / "rtm-autoresearch-1309-reroute.json"
        ).read_bytes()
    )
    assert (
        route.digest(raw) == key
        and route.digest(doc) == route.LOCK == raw["source"] == previous["source"]
    )
    assert raw["names"] == route.ORDER
    _, y, _ = plan.age.controls()["pairs"]
    p = np.array([[path[k]["joint"] for k in route.ORDER] for path in doc["paths"]])[
        ..., 1
    ].sum(-1)
    cost = ((p - y.reshape(128, 1, 64)) ** 2).mean(-1).reshape(64, 2, -1)
    for k, v in zip(route.ORDER, cost.mean((0, 1)), strict=True):
        assert abs(previous["brier"][k.replace("_stale", "_persist")] - v) < 1e-12
    bench = min(previous["brier"].values())
    ok = np.array(raw["grid"])[..., 0].astype(bool)
    result = {
        name: best(cost[:, :, s], ok[:, s, s], bench)
        for name, s in (
            ("conflict", slice(0, 4)),
            ("risk", slice(4, 8)),
            ("both", slice(None)),
        )
    }
    assert (
        result["both"]["loss"]["causal"]
        <= min(result[k]["loss"]["causal"] for k in ("conflict", "risk")) + 1e-12
    )
    return {
        "run": 1311,
        "source": key,
        "benchmark": bench,
        "newTargets": 0,
        "eligible": False,
        "results": result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", required=True)
    b.decoder.print_report(report(parser.parse_args().grid))
