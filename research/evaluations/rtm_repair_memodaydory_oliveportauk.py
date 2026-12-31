"""Store the relation-induced change, preserving the full view for reading."""

import json

import numpy as np
import rtm_repair_memodaydory_beechlaketern as one
import rtm_repair_memodaydory_grayheathwren as b
import rtm_repair_memodaydory_hazelpineauk as a
import torch
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES, cell, check_grad

SEEDS = range(324901001, 324901009)


class State(one.State):
    def read(self, features):
        y, h, logits = super().read(features)
        if self.mode == "delta":
            _, neutral = cell(features, self.h, self.w, "late")
            h = h - neutral
        return y, h, logits


def forward(
    data, core, w, mode, ratio, trace=None, losses=None, examples=None, gates=None
):
    if mode != "delta":
        return one.forward(data, core, w, mode, ratio, trace, losses, examples, gates)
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
        if examples is not None:
            residual = data[-1][:, t] - center
            target = torch.stack([((2 * residual - d) * d).sum(1) for d in (dp, dm)], 1)
            examples.append((phi, target))
        if len(w) == 80:
            gain = torch.ones_like(z)
        else:
            score = phi @ w[80:].view(8, 2)
            strength = score.max(1).values.clamp(0.0, 0.002) / 0.002
            gain = torch.where(score[:, 0] >= score[:, 1], strength, -strength)
        if gates is not None:
            gates.append(gain)
        view = (raw + gain[:, None, None] * dr).tanh()
        tilt = (view @ w[72:76]).exp()
        if losses is not None:
            losses.append(-z.log().mean())
        factor = tilt / (tilt * now).sum(1, keepdim=True)
        ans = ((now * factor)[:, :, None] * cond).sum(1)
        result.append(ans)
        h = view - raw.tanh()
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
        if trace is not None:
            trace.append((state[0].numpy(), h[0].numpy(), ans[0].numpy()))
    return torch.stack(result, 1)


@torch.enable_grad()
def learn(data, core):
    w = 0.2 * torch.sin(1.7 * torch.arange(1, 77, dtype=torch.float64))
    w = torch.cat((w, w.new_zeros(4))).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.03)
    curve = []

    def loss(params):
        parts = []
        y = forward(data, core, params, "delta", 1.0, losses=parts)
        return (y - data[-1]).square().sum(-1).mean() + 0.25 * torch.stack(parts).mean()

    for _ in range(24):
        opt.zero_grad()
        value = loss(w)
        curve.append(value.item())
        value.backward()
        opt.step()
    return w.detach().numpy().copy(), curve, check_grad(loss, w)


def step(data, core, w, mode, ratio, state, h, t, policy, force=None):
    assert mode == "delta"
    next_state, view, *rest = b.step(
        data, core, w, "memory", ratio, state, h, t, policy, force
    )
    _, neutral, *_ = b.step(data, core, w, "late", ratio, state, h, t, policy, 0.0)
    if force == 0.0:
        assert torch.equal(view, neutral)
    return (next_state, view - neutral, *rest)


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
            data, core, torch.from_numpy(a.signed(w.numpy(), 0.0)), "stateless", ratio
        )
        error = max(error, float(abs(ref - torch.stack(answers, 1)).max()))
    assert error < 1e-10
    return [torch.cat(z).numpy() for z in zip(*rows, strict=True)], error


def solve(rows, data, core, w, mode, ratio, objective=3):
    options = []
    losses = []
    for k in b.PENALTIES:
        params = np.append(w, b.ridge(rows[0], rows[objective], k))
        options.append(params)
        losses.append(a.measures(data, core, params, forward, mode, ratio)[1])
    best = b.choose(losses)
    return options[best], [b.PENALTIES[best], losses]


def train(first, coef, n=8):
    data = a.matched(first, coef, n)
    dev = a.matched(first + 10000, coef, n)
    models, curves = a.fit(data)
    a.calibrate(models, curves, data, dev)
    teacher = a.matched(first + 20000, coef, n)
    curves.update(policies={}, checks={})
    models["delta"], curves["delta"], curves["delta_grad"] = learn(
        data, models["adjust"]
    )
    params = models["adjust"], models["delta"], "delta", 1.0
    rows, curves["checks"]["gated"] = credit(teacher, *params)
    models["gated"], curves["policies"]["gated"] = solve(rows, dev, *params)
    for key, base in b.PATHS.items():
        tag = "classic" if key == "gated" else key
        params = models["adjust"], models[base], *a.FAMILIES[base]
        rows, curves["checks"][tag] = b.credit(teacher, *params)
        models[tag], curves["policies"][tag] = b.solve(rows, dev, *params)
    curves["penalty"] = curves["policies"]["gated"]
    models["drev"] = a.signed(models["delta"], -1.0)
    models["doff"] = a.signed(models["delta"], 0.0)
    return models, curves


def routes():
    paths = b.routes()
    for key in ("memory", "disable", "nofeed", "neither", "half", "contrary"):
        w, _, ratio = paths[key]
        paths[key] = (
            w,
            "stateless" if key in ("disable", "neither") else "delta",
            ratio,
        )
    paths["classic"] = ("classic", "memory", 1.0)
    for k in ("delta", "drev", "doff"):
        paths[k] = (k, "delta", 1.0)
    paths["identity"] = ("doff", "stateless", 1.0)
    return paths


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    settings = {"paths_fn": routes, "cls": State, "execute": forward}
    r = a.run(seed, k, kind, interrupt, coef, flips, models, **(settings | kw))
    data, values, tags = r["_pending"]
    assert np.array_equal(values[tags.index("identity")], values[tags.index("doff")])
    gates = []
    forward(
        data,
        models["adjust"],
        torch.from_numpy(models["gated"]),
        "delta",
        1.0,
        gates=gates,
    )
    r["gains"] = [z.item() for z in gates]
    return r


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
