"""R1299. Compare exact conditional inference with separation at onset or at entry."""

import argparse

import numpy as np
import rtm_trust_library_assess as base
import rtm_trust_library_joint as study
import torch

prev, b = base.prev, base.b


def controls(key):
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == key and doc["source"] == base.BASE == study.LOCK
    assert max(doc["maxErrors"].values()) < 1e-10
    direct = b.fresh.read(base.direct.PATH)
    assert study.digest(direct) == base.LOCK
    inputs, p = prev.controls(study.LOCK)
    keys = []
    for k, states in doc["states"].items():
        a = np.asarray(states)
        assert a.shape == (192, 64, 4, 2) and a.min() >= 0
        np.testing.assert_allclose(a.sum((2, 3)), 1, rtol=0, atol=1e-10)
        keys.append(k)
        for g, r in p.items():
            assert k not in r
            r[k] = prev.origin.shape(a[..., 1].sum(-1).clip(0, 1), g)
    for g, r in p.items():
        for name, v in direct["outputs"].items():
            assert name not in r
            r[name] = np.array(v[g])
    assert len(keys) == 6
    return inputs, p, keys


def report(key):
    inputs, p, keys = controls(key)
    primary = "joint_linked"
    diag = {}
    for g, (_, y, phase) in inputs.items():
        costs = {k: (v - y) ** 2 for k, v in p[g].items()}
        rows = {}
        for n in keys:
            ref = "library_" + n.split("_")[1]
            vs = {}
            for label in ("age_both", ref, "start_" + n.split("_")[1]):
                if label == n:
                    continue
                delta = costs[label] - costs[n]
                vs[label] = prev.stats.compare(delta, g == "pairs") | {
                    "phases": [float(delta[phase == i].mean()) for i in range(5)],
                    "bothReturns": float(delta[phase >= 3].mean()),
                }
            rows[n] = {"brier": float(costs[n].mean()), "vs": vs}
        diag[g] = rows
    result = prev.score.evaluate(inputs, p, primary, "age_both")
    safe = all(
        min(rows[primary]["vs"]["age_both"]["phases"][1:]) >= 0
        for rows in diag.values()
    )
    return {
        "run": 1299,
        "newTargets": 0,
        "eligible": False,
        "primary": primary,
        "source": key,
        "detail": diag,
        "tool": result,
        "safe": safe,
        "pass": safe and result["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
