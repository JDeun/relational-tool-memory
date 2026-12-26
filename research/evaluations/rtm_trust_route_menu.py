"""R1316. Can any single-path choice protect every family against every baseline?"""

import json

import numpy as np
import rtm_trust_route_safety as check
import torch

gate, study, b = check.gate, check.study, check.b


def bounds(cost, allow):
    joint = (cost[:, 0, :, None] + cost[:, 1, None, :]) / 2
    assert allow.shape == joint.shape and allow.diagonal(axis1=1, axis2=2).all()
    best = np.where(allow, joint, np.inf).min((1, 2))
    free = cost.min(2).mean(1)
    same = cost.mean(1).min(1)
    assert (free <= best + check.EPS).all() and (best <= same + check.EPS).all()
    return {"same": same, "causal": best, "free": free}


def report():
    grid = b.fresh.read(gate.route.PATH)
    assert gate.digest(grid) == gate.LOCK
    prev = json.loads(
        (study.reserve.win.root / "rtm-autoresearch-1311-route.json").read_bytes()
    )
    assert prev["source"] == gate.LOCK
    costs, _, _ = check.score.controls(gate.route.LOCK)
    refs = {k: v[0].reshape(64, -1).mean(1) for k, v in costs.items()}
    matrix = np.stack(
        [refs[k.replace("_stale", "_persist")] for k in grid["names"]], axis=1
    )
    loss = np.stack(
        [costs[k.replace("_stale", "_persist")][0].mean(1) for k in grid["names"]],
        axis=1,
    ).reshape(64, 2, 8)
    np.testing.assert_allclose(matrix, loss.mean(1), rtol=0, atol=1e-12)
    allow = np.array(grid["grid"])[..., 0].astype(bool)
    rows = {}
    for mode, x in bounds(loss, allow).items():
        assert abs(x.mean() - prev["results"]["both"]["loss"][mode]) < 1e-12
        if mode == "causal":
            np.testing.assert_allclose(
                x, prev["results"]["both"]["pairCosts"], atol=1e-12, rtol=0
            )
        scores = {
            name: study.choice.old.study.compare(r - x, True)
            for name, r in refs.items()
        }
        focal = min(scores, key=lambda k: min(scores[k]["families"]))
        f = int(np.argmin(scores[focal]["families"]))
        rows[mode] = {
            "loss": float(x.mean()),
            "pair": x.tolist(),
            "by": scores,
            "binding": focal,
            "familyIndex": f,
            "minFamily": scores[focal]["families"][f],
            "minLower": min(v["ci"][0] for v in scores.values()),
            "minGain": min(v["gain"] for v in scores.values()),
            "excluded": any(not s["pass"] for s in scores.values()),
        }
    return {
        "run": 1316,
        "source": gate.LOCK,
        "eligible": False,
        "newTargets": 0,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
