"""Separate a sign symmetry of the cell from genuinely different optimization."""

import json

import numpy as np
import rtm_repair_memodaydory_hazelpineauk as a
import torch

SEEDS = range(322301001, 322301009)


def flip(w):
    return torch.cat((w[:48], -w[48:72], w[72:]))


@torch.enable_grad()
def optimize(models, curves, data):
    start = torch.cat(
        (
            0.2 * torch.sin(1.7 * torch.arange(1, 77, dtype=torch.float64)),
            torch.zeros(4, dtype=torch.float64),
        )
    )
    params = [p.requires_grad_() for p in (start.clone(), flip(start), flip(start))]
    optim = [torch.optim.Adam([w], lr=0.03) for w in params]
    records = []
    for i in range(24):
        step = []
        for j, (w, opt) in enumerate(zip(params, optim, strict=True)):
            opt.zero_grad()
            terms = []
            effective = flip(w) if j == 1 else w
            y = a.forward(
                data, models["adjust"], effective, "memory", 1.0, losses=terms
            )
            loss = (y - data[-1]).square().sum(-1).mean() + 0.25 * torch.stack(
                terms
            ).mean()
            loss.backward()
            opt.step()
            st = opt.state[w]
            step.append(
                (
                    loss.detach(),
                    w.grad.detach(),
                    st["exp_avg"],
                    st["exp_avg_sq"],
                    w.detach(),
                )
            )
        u, v, t = step
        err = [
            float((x - (flip(y) if k in (1, 2, 4) else y)).abs().max())
            for k, (x, y) in enumerate(zip(u, v, strict=True))
        ]
        assert max(err) < 1e-10 and abs(float(u[0]) - curves["memory"][i]) < 1e-10
        records.append([*err, float(t[0])])
    assert np.max(abs(params[0].detach().numpy() - models["memory"])) < 1e-10
    models["mirror"] = flip(params[1].detach()).numpy().copy()
    curves["mirror"] = records
    return params[2].detach().numpy().copy()


def train(first, coef, n=8):
    data = a.matched(first, coef, n)
    dev = a.matched(first + 10000, coef, n)
    models, curves = a.fit(data)
    a.calibrate(models, curves, data, dev)
    other = optimize(models, curves, data)
    stats = {}
    for k, g in a.GAINS.items():
        models["other" + k] = a.signed(other, g)
        stats[k] = a.measures(dev, models["adjust"], models["other" + k])
    curves["other"] = stats
    models["second"] = models["other" + a.best(stats)]
    return models, curves


def routes():
    names = ["mirror", "second", *("other" + k for k in a.GAINS)]
    return {**a.routes(), **{name: (name, "memory", 1.0) for name in names}}


def run(seed, k, kind, interrupt, coef, flips, models):
    return a.run(seed, k, kind, interrupt, coef, flips, models, paths_fn=routes)


def study(seeds):
    result = a.study(seeds, train=train, paths_fn=routes)
    for batch in result["batches"]:
        for r in batch:
            assert r["scores"]["mirror"] == r["scores"]["plus"]
            assert r["diag"]["brier_plus"] == r["diag"]["brier_mirror"]
    return result


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
