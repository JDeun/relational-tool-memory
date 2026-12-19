"""R1411. Risk under controlled persistence, using the same signed outcomes as R1409."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import rtm_trust_pool_score as score
import rtm_trust_pool_transfer as transfer
import torch

grade, trial = score.grade, score.trial
REFS = ("posterior", "pooled", "reverse_rate", "posterior_mix", "half_transfer")


def risks(y, m, arms):
    out = {}
    for k, v in arms.items():
        costs = ((v - y[:, None]) ** 2).mean(-1)
        out[k] = np.stack([grade.estimate(costs, m, flip) for flip in (True, False)])
    return out


def panel(data, base):
    for k, v in base["strata"].items():
        np.testing.assert_allclose(v, data[k][1], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            base["shiftedStrata"][k], data[k][0], atol=1e-12, rtol=0
        )
    d = {k: (1 - transfer.RHO) * a[0] + transfer.RHO * a[1] for k, a in data.items()}
    vs = {k: grade.compare(a - d["partial"]) for k, a in d.items() if k != "partial"}
    passed = all(
        vs[k]["gain"] > 0 and vs[k]["bounds"][0] > 0 and min(vs[k]["families"]) > 0
        for k in REFS
    )
    benefits = (data["posterior"] - data["pooled"]).mean(1).T
    avg = benefits.mean(0)
    interval = score.pool.sensitivity.interval
    return {
        "pass": passed,
        "vs": vs,
        "brier": {k: float(v.mean()) for k, v in d.items()},
        "constantTransfer": {
            "gains": avg.tolist(),
            "byFamily": benefits.tolist(),
            "mean": interval([avg]),
            "allFamilies": interval(benefits),
        },
    }


def report(head):
    trial.verify.publication(
        [
            transfer.PATH,
            score.model.PATH,
            score.pool.PATH,
            Path(__file__),
            Path(transfer.__file__),
            Path(score.__file__),
        ],
        head,
    )
    doc = json.loads(gzip.decompress(transfer.PATH.read_bytes()))
    assert doc == transfer.prepare()
    inputs = score.b.fresh.read(score.model.PATH)
    base = json.loads(
        (score.pool.root / "rtm-autoresearch-1409-pool.json").read_bytes()
    )
    assert score.digest(inputs) == base["predictions"]
    assert score.digest(json.loads(score.pool.PATH.read_bytes())) == score.model.LOCK
    y, _, m, old, _ = score.targets()
    arms = old | {
        k: np.array(v) for d in (inputs, doc) for k, v in d["predictions"].items()
    }
    assert len(arms) == 49
    panels = {}
    for k, start in (("usual", 0), ("shifted", 8)):
        sl = slice(start, start + 8)
        data = risks(y[sl], m[sl], {k: v[sl] for k, v in arms.items()})
        panels[k] = panel(data, base["panels"][k])
    return {
        "run": 1411,
        "publication": head,
        "predictions": score.digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "rho": doc["rho"],
        "panels": panels,
        "pass": all(r["pass"] for r in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("publication")
    torch.set_num_threads(1)
    score.b.decoder.print_report(report(parser.parse_args().publication))
