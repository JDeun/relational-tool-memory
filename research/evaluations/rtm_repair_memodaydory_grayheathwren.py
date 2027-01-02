"""Counterfactual targets for a posterior calculator and recurrent alternatives."""

import json

import numpy as np
import rtm_repair_memodaydory_beechlaketern as one
import rtm_repair_memodaydory_hazelpineauk as a
import torch
from rtm_repair_memodaydory_beechlaketern import PENALTIES, State, forward
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES

SEEDS = range(324301001, 324301009)

PATHS = {
    "gated": "memory",
    "calculator": "flat",
    "readgate": "output",
    "hidgate": "writeonly",
    "postgate": "feedonly",
}


def step(data, core, w, mode, ratio, state, h, t, policy, force=None):
    p, e, _, obs, masks, tabs, _, _, _ = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )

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
    dr = (1 + h) * (relation @ w[48:72].view(6, 4))

    def read(gain, now=now, raw=raw, dr=dr, cond=cond):
        v = now * ((raw + gain * dr).tanh() @ w[72:76]).exp()
        return (v[:, :, None] * cond).sum(1) / v.sum(1, keepdim=True)

    center = read(0.0)
    dp = read(1.0) - center
    dm = read(-1.0) - center
    phi = torch.stack(
        (
            torch.ones_like(z),
            2 * z - 1,
            now.square().sum(1),
            (now - prev).abs().sum(1),
            center.max(1).values,
            dp.abs().sum(1),
            dm.abs().sum(1),
            (dp * dm).sum(1),
        ),
        1,
    )
    if force is None:
        score = (phi[:, :, None] * policy).sum(1)
        strength = score.max(1).values.clamp(0.0, 0.002) / 0.002
        gain = torch.where(score[:, 0] >= score[:, 1], strength, -strength)
    else:
        gain = z.new_full(z.shape, force)
    view = (raw + gain[:, None, None] * dr).tanh()
    tilt = (view @ w[72:76]).exp()
    factor = tilt / (tilt * now).sum(1, keepdim=True)
    ans = ((now * factor)[:, :, None] * cond).sum(1)
    if mode == "stateless":
        h = torch.zeros_like(view)
    else:
        h = raw.tanh() if mode == "late" else view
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
    alpha = (info @ w[76:80]).sigmoid()[:, None]
    fraction = {0.0: 0.0, 0.5: 0.5, 1.0: alpha, -1.0: 1 - alpha}[ratio]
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
    return state, h, ans, phi, center, torch.stack((dp, dm), 1)


def credit(data, core, w, mode, ratio, policy=None):
    p = data[0]
    state = p[:, None] * p.new_tensor(MASS)[None, :, None, None, None]
    h = p.new_zeros((len(p), 9, 4))
    w = torch.from_numpy(w)
    cold = policy is None
    if cold:
        policy = p.new_zeros((len(p), 8, 2))
    step_args = data, core, w, mode, ratio
    answers = []
    rows = []
    error = 0.0
    for i in range(20):
        current = step(*step_args, state, h, i, policy)
        answers.append(current[2])
        phi, center, d = current[3:]
        residual = data[-1][:, i] - center
        now = ((2 * residual[:, None] - d) * d).sum(2)
        values = []
        for sign in (0.0, 1.0, -1.0):
            s, v, y, *_ = step(*step_args, state, h, i, policy, sign)
            losses = [(y - data[-1][:, i]).square().sum(1)]
            for j in range(i + 1, min(20, i + 4)):
                s, v, y, *_ = step(*step_args, s, v, j, policy)
                losses.append((y - data[-1][:, j]).square().sum(1))
            values.append(torch.stack(losses, 1))
        delta = values[0][:, None] - torch.stack(values[1:], 1)
        error = max(error, float(abs(delta[:, :, 0] - now).max()))
        later = delta[:, :, 1:].sum(2)
        combined = delta.mean(2)
        length = delta.shape[2]
        assert float(abs(length * combined - now - later).max()) < 1e-10
        if mode == "late" and not ratio:
            assert float(abs(later).max()) < 1e-10
        rows.append((phi, now, later / max(1, length - 1), combined))
        state, h = current[:2]
    if cold:
        ref = a.forward(
            data, core, torch.from_numpy(a.signed(w.numpy(), 0.0)), mode, ratio
        )
        error = max(error, float(abs(ref - torch.stack(answers, 1)).max()))
    assert error < 1e-10
    return [torch.cat(z).numpy() for z in zip(*rows, strict=True)], error


def ridge(x, y, k):
    return np.linalg.solve(x.T @ x + k * np.eye(8), x.T @ y)


def choose(scores):
    return min(range(5), key=lambda j: (scores[j], -PENALTIES[j]))


def solve(rows, data, core, w, mode, ratio, objective=3):
    options = []
    losses = []
    for k in PENALTIES:
        params = np.append(w, ridge(rows[0], rows[objective], k))
        options.append(params)
        losses.append(a.measures(data, core, params, forward, mode, ratio)[1])
    best = choose(losses)
    return options[best], [PENALTIES[best], losses]


def datasets(first, coef, n):
    data = a.matched(first, coef, n)
    dev = a.matched(first + 10000, coef, n)
    models, curves = a.fit(data)
    a.calibrate(models, curves, data, dev)
    teacher = a.matched(first + 20000, coef, n)
    curves.update(policies={}, checks={})
    return models, curves, teacher, dev


def train(first, coef, n=8):
    models, curves, teacher, dev = datasets(first, coef, n)
    for key, base in PATHS.items():
        params = models["adjust"], models[base], *a.FAMILIES[base]
        rows, curves["checks"][key] = credit(teacher, *params)
        models[key], curves["policies"][key] = solve(rows, dev, *params)
    curves["penalty"] = curves["policies"]["gated"]
    return models, curves


def routes():
    return {
        **one.routes(),
        **{k: (k, *a.FAMILIES[v]) for k, v in PATHS.items() if k != "gated"},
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
