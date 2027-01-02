"""Compare immediate supervision with single-pulse finite horizon credit."""

import json

import numpy as np
import rtm_repair_memodaydory_beechlaketern as one
import rtm_repair_memodaydory_hazelpineauk as a
import torch
from rtm_repair_memodaydory_beechlaketern import PENALTIES, State, forward
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES

SEEDS = range(323301001, 323301009)


def pulse_path(data, core, w, index, direction):
    p, e, _, obs, masks, tabs, _, _, _ = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    result = []
    h = p.new_zeros((len(p), 9, 4))
    for t in range(20):
        mass = state * obs[:, t, None]
        z = mass.sum((1, 2, 3, 4))
        post = mass / z[:, None, None, None, None]
        c = post.sum(-1)
        now = c.sum((2, 3))
        prev = state.sum((2, 3, 4))
        avg = post[..., 1].sum(1) / c.sum(1).clamp_min(1e-100)
        delta = post[..., 1] / c.clamp_min(1e-100) - avg[:, None]
        signs = (c * delta * (2 * avg[:, None] - 1)).sum((2, 3)) / now.clamp_min(1e-100)
        power = (c * delta.square()).sum((2, 3)) / now.clamp_min(1e-100)
        v = post[:, :, 0] + torch.where(
            masks[:, t, None, :, None], post[:, :, 1].flip(-1), post[:, :, 1]
        )
        mass_answer = v.flatten(2) @ tabs[:, t]
        cond = mass_answer / now.clamp_min(1e-100)[..., None]
        base = mass_answer.sum(1, keepdim=True)
        features = torch.cat(
            [
                torch.stack(
                    [
                        torch.ones_like(now),
                        (2 * z[:, None] - 1).expand_as(now),
                        now,
                        now - prev,
                    ],
                    2,
                ),
                base.expand_as(cond),
            ],
            2,
        )
        relation = torch.cat([signs[..., None], power[..., None], cond - base], 2)
        relation = relation / (0.0001 + relation.square()).sqrt()
        raw = features @ w[:32].view(8, 4) + h @ w[32:48].view(4, 4)
        r = direction if t == index else 0.0
        view = (raw + r * (1 + h) * (relation @ w[48:72].view(6, 4))).tanh()
        tilt = (view @ w[72:76]).exp()
        factor = tilt / (tilt * now).sum(1, keepdim=True)
        ans = ((now * factor)[:, :, None] * cond).sum(1)
        result.append(ans)
        h = view
        info = torch.stack(
            (
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ),
            1,
        )
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        alpha = (info @ w[76:]).sigmoid()[:, None]
        fraction = alpha
        carried = post * (1 + fraction * (factor - 1))[:, :, None, None, None]
        u = (1 - forget) * carried + forget * carried.sum(1, keepdim=True) * prior
        v = 0.9 * u + 0.05 * (u[:, :, :, GROUP[1]] + u[:, :, :, GROUP[2]])
        history = e[:, t + 2 : t + 5, 40].flip(-1)
        r = scale * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        l = lag * torch.cat([history, -history], 1)
        rho = (
            0.16
            + torch.cat([r.expand(len(p), 3, 2), l[..., None].expand(-1, -1, 2)], 1)[
                ..., None, None
            ]
        )
        state = ((1 + rho) * v + (1 - rho) * v.flip(-1)) * 0.5
    return torch.stack(result, 1)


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
    curves["pulse"] = [
        max(errors),
        int((np.sign(t) != np.sign(future)).sum()),
        int(((t * future) < 0).sum()),
    ]
    models["instant"], curves["nowpenalty"] = solve(x, t, dev, models)
    models["gated"], curves["penalty"] = solve(x, future, dev, models)
    return models, curves


def solve(x, t, dev, models):
    options = []
    losses = []
    for penalty in PENALTIES:
        policy = np.linalg.solve(x.T @ x + penalty * np.eye(8), x.T @ t)
        w = np.append(models["memory"], policy)
        options.append(w)
        losses.append(a.measures(dev, models["adjust"], w, fn=forward)[1])
    best = min(range(5), key=lambda i: (losses[i], -PENALTIES[i]))
    return options[best], [PENALTIES[best], losses]


def routes():
    return {**one.routes(), "instant": ("instant", "memory", 1.0)}


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    settings = {"paths_fn": routes, "cls": State, "execute": forward}
    return one.run(seed, k, kind, interrupt, coef, flips, models, **(settings | kw))


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
