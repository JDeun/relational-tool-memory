"""R792. Learn reliability of a simulated provenance notice from earlier traces alone."""

import numpy as np
import rtm_population_trust as pop
import rtm_source_cue as cue
import torch


def paths(x, y):
    assert x.shape == (32, 2, 64, 4) and y.shape == (32, 64)
    rng = np.random.default_rng(79201)
    order = np.stack([rng.permutation(32) for _ in range(512)])
    swap = rng.random(order.shape) < 0.5
    u = rng.random(order.shape)
    order, swap, u = (np.vstack(pair) for pair in ((order, order), (swap, ~swap), (u, u)))
    panel = x[order, swap.astype(int)]
    a, c, d, r = np.moveaxis(panel[:, :, :8], -1, 0)
    np.testing.assert_allclose(d, c + r * (a - c), rtol=0, atol=1e-10)
    return a, c, d, r, panel[:, :, -1, 3], y[order, :8], swap, u


def schedules():
    return {
        "high": np.full(32, 0.9),
        "random": np.full(32, 0.5),
        "low": np.full(32, 0.1),
        "drop": np.repeat([0.9, 0.1], 16),
        "recovery": np.repeat([0.1, 0.9], 16),
    }


def online(evidence):
    belief = pop.starting_trust(evidence)
    np.testing.assert_allclose(belief, pop.starting_trust(evidence, 34), rtol=0, atol=1e-12)
    return {"adaptive": belief}


def summary(loss, window):
    means = {k: v[:, window].mean(axis=1) for k, v in loss.items()}
    gains = means["ignore"] - means["adaptive"]
    return {
        "brier": {k: float(v.mean()) for k, v in means.items()},
        "gain": float(gains.mean()),
        "orderQuantiles": np.quantile(gains, [0.025, 0.5, 0.975]).tolist(),
    }


def study(x, y, novel, seal, learner=online):
    a, c, d, r, final, label, swap, u = paths(x, y)
    results = {}
    for key, rates in schedules().items():
        match = (u < rates) ^ swap
        evidence = np.where(match, final, 1 - final)
        beliefs = learner(evidence)
        loss = {"ignore": ((d - label) ** 2).mean(axis=-1)}
        for name, h in {"fixed": 0.9, "known": rates, **beliefs}.items():
            prior = np.where(match, h, 1 - h)
            pred = c + cue.update(r, prior[..., None]) * (a - c)
            loss[name] = ((pred - label) ** 2).mean(axis=-1)
        result = summary(loss, slice(None))
        result["meanTrust"] = beliefs["adaptive"].mean(axis=0).tolist()
        if key in ("drop", "recovery"):
            result["after"] = summary(loss, slice(16, 24))
            result["pass"] = result["after"]["gain"] >= -0.001
        else:
            result["pass"] = result["gain"] >= (-0.0005 if key == "random" else 0.001)
        results[key] = result
    return {"source": seal, "scenarios": results, "pass": all(r["pass"] for r in results.values())}


def report(sources, run=792, learner=online):
    cohorts = {str(k): study(*row, learner) for k, *row in sources}
    return {
        "run": run,
        "newTargets": 0,
        "simulatedNotices": True,
        "orders": 1024,
        "seed": 79201,
        "cohorts": cohorts,
        "advance": all(c["pass"] for c in cohorts.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cue.b.decoder.print_report(report(cue.symmetric.cohorts()))
