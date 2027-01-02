"""Use one output for the answer and the other for subsequent memory."""

import json

import numpy as np
import rtm_repair_memodaydory_grayheathwren as b
import rtm_repair_memodaydory_hazelpineauk as a
import torch
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES, cell

SEEDS = range(324501001, 324501009)


class State(a.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        super().__init__(p, ar, core, w[:80], mode, ratio)
        self.policy = w[80:].reshape(8, 2) if len(w) > 80 else None

    def read(self, features):
        if self.policy is None:
            return super().read(features)
        f, _, p, _ = features
        center = cell(features, self.h, self.w, "blind")[0]
        dp = cell(features, self.h, self.w, "memory")[0] - center
        dm = cell(features, self.h, self.w, "reverse")[0] - center
        phi = np.array(
            [
                1.0,
                f[0, 1],
                p @ p,
                abs(f[:, 3]).sum(),
                center.max(),
                abs(dp).sum(),
                abs(dm).sum(),
                dp @ dm,
            ]
        )
        base = self.w
        reading, saving = np.clip(phi @ self.policy / 0.002, 0.0, 1.0)
        current, _ = cell(features, self.h, a.signed(base, reading), "memory")
        self.w = a.signed(base, saving)
        try:
            _, h, logits = super().read(features)
            return current, h, logits
        finally:
            self.w = base


def forward(data, core, w, mode, ratio, trace=None, losses=None, gates=None):
    if len(w) == 80:
        return a.forward(data, core, w, mode, ratio, trace, losses)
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
        powers = ((phi @ w[80:].view(8, 2)) / 0.002).clamp(0.0, 1.0)
        if gates is not None:
            gates.append(powers)
        ans = read(powers[:, 0, None, None])
        gain = powers[:, 1]
        view = (raw + gain[:, None, None] * dr).tanh()
        tilt = (view @ w[72:76]).exp()
        if losses is not None:
            losses.append(-z.log().mean())
        factor = tilt / (tilt * now).sum(1, keepdim=True)
        result.append(ans)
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
        if trace is not None:
            trace.append((state[0].numpy(), h[0].numpy(), ans[0].numpy()))
    return torch.stack(result, 1)


def split(rows, k):
    phi, current, future, _ = rows
    n = len(phi) // 20
    return np.stack(
        [b.ridge(phi, current[:, 0], k), b.ridge(phi[:-n], future[:-n, 0], k)], 1
    )


def tie(w, output):
    v = w.copy()
    v[80:].reshape(8, 2)[:, 1 - output] = w[80:].reshape(8, 2)[:, output]
    return v


def solve(rows, data, core, w, mode, ratio):
    options = [np.append(w, split(rows, k)) for k in b.PENALTIES]
    scores = [
        a.measures(data, core, params, forward, mode, ratio)[1] for params in options
    ]
    idx = b.choose(scores)
    return options[idx], [b.PENALTIES[idx], scores]


def train(first, coef, n=8):
    models, curves, teacher, dev = b.datasets(first, coef, n)
    for key, base in b.PATHS.items():
        params = models["adjust"], models[base], *a.FAMILIES[base]
        rows, curves["checks"][key] = b.credit(teacher, *params)
        models[key], curves["policies"][key] = solve(rows, dev, *params)
    models["tiedread"] = tie(models["gated"], 0)
    models["tiedstate"] = tie(models["gated"], 1)
    return models, curves


def routes():
    return {**b.routes(), **{k: (k, "memory", 1.0) for k in ("tiedread", "tiedstate")}}


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    settings = {"paths_fn": routes, "cls": State, "execute": forward}
    r = a.run(seed, k, kind, interrupt, coef, flips, models, **(settings | kw))
    data = r["_pending"][0]
    trace, other, gates = [], [], []
    forward(
        data,
        models["adjust"],
        torch.from_numpy(models["gated"]),
        "memory",
        1.0,
        trace,
        gates=gates,
    )
    forward(
        data,
        models["adjust"],
        torch.from_numpy(models["tiedstate"]),
        "memory",
        1.0,
        other,
    )
    assert all(
        np.array_equal(u[0], v[0]) and np.array_equal(u[1], v[1])
        for u, v in zip(trace, other, strict=True)
    )
    r["split"] = torch.cat(gates).tolist()
    return r


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
