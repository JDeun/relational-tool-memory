"""Compare returns with and without finite-horizon normalization."""

import json

import numpy as np
import rtm_repair_memodaydory_beechlaketern as one
import rtm_repair_memodaydory_hazelpineauk as a
import torch
from rtm_repair_memodaydory_beechlaketern import State, forward
from rtm_repair_memodaydory_cedarhavengull import pulse_path, solve

SEEDS = range(324101001, 324101009)


def train(first, coef, n=8):
    data = a.matched(first, coef, n)
    dev = a.matched(first + 10000, coef, n)
    models, curves = a.fit(data)
    a.calibrate(models, curves, data, dev)
    teacher = a.matched(first + 20000, coef, n)
    samples = []
    blank = np.append(models["memory"], np.zeros(16))
    y = forward(
        teacher,
        models["adjust"],
        torch.from_numpy(blank),
        "memory",
        1.0,
        examples=samples,
    )
    ref = a.forward(
        teacher, models["adjust"], torch.from_numpy(models["zero"]), "memory", 1.0
    )
    assert float(abs(y - ref).max()) < 1e-10
    x, t = [torch.cat(row).numpy() for row in zip(*samples, strict=True)]
    effects = []
    errors = []
    baseline = (ref - teacher[-1]).square().sum(-1)
    for i, (_, target) in enumerate(samples):
        row = []
        for j, sign in enumerate((1.0, -1.0)):
            yp = pulse_path(
                teacher, models["adjust"], torch.from_numpy(models["memory"]), i, sign
            )
            assert torch.equal(yp[:, :i], ref[:, :i]) or torch.allclose(
                yp[:, :i], ref[:, :i], rtol=0, atol=1e-10
            )
            gain = baseline - (yp - teacher[-1]).square().sum(-1)
            err = float(abs(gain[:, i] - target[:, j]).max())
            assert err < 1e-10
            errors.append(err)
            row.append(gain[:, i : i + 4].sum(1))
        effects.append(torch.stack(row, 1))
    future = torch.cat(effects).numpy()

    mean = average(future, len(teacher[0]))
    valid = (np.abs(t) > 1e-6) & (np.abs(mean) > 1e-6)
    curves["contrast"] = [
        max(errors),
        int(valid.sum()),
        int((valid & (t * mean < 0)).sum()),
    ]
    curves["policies"] = {}
    for key, y in (
        ("gated", mean),
        ("total", future),
        ("quarter", future / 4),
        ("instant", t),
    ):
        models[key], curves["policies"][key] = solve(x, y, dev, models)
    curves["penalty"] = curves["policies"]["gated"]
    return models, curves


def average(future, n):
    horizon = np.repeat(np.minimum(4, np.arange(20, 0, -1)), n)[:, None]
    return future / horizon


def routes():
    return {
        **one.routes(),
        **{k: (k, "memory", 1.0) for k in ("total", "quarter", "instant")},
    }


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    settings = {"paths_fn": routes, "cls": State, "execute": forward}
    return one.run(seed, k, kind, interrupt, coef, flips, models, **(settings | kw))


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
