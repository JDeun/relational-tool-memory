"""Use target-specific gains to choose how much to trust each signed relation."""

import json

import numpy as np
import rtm_repair_memodaydory_hazelpineauk as a
import torch
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES, cell

SEEDS = range(322901001, 322901009)
PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)


def select(scores):
    idx = int(scores[1] > scores[0])
    return (1 - 2 * idx) * min(1.0, max(0.0, float(scores[idx])) / 0.002)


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
        self.w = a.signed(base, select(phi @ self.policy))
        try:
            return super().read(features)
        finally:
            self.w = base


def forward(
    data, core, w, mode, ratio, trace=None, losses=None, examples=None, gates=None
):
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
        if examples is not None:
            residual = data[-1][:, t] - center
            target = torch.stack([((2 * residual - d) * d).sum(1) for d in (dp, dm)], 1)
            examples.append((phi, target))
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
    options = []
    losses = []
    for penalty in PENALTIES:
        policy = np.linalg.solve(x.T @ x + penalty * np.eye(8), x.T @ t)
        w = np.append(models["memory"], policy)
        options.append(w)
        losses.append(a.measures(dev, models["adjust"], w, fn=forward)[1])
    best = min(range(5), key=lambda i: (losses[i], -PENALTIES[i]))
    curves["penalty"] = [PENALTIES[best], losses]
    models["gated"] = options[best]
    return models, curves


def routes():
    paths = a.routes()
    for tag in ("memory", "disable", "nofeed", "neither", "half", "contrary"):
        _, mode, ratio = paths[tag]
        paths[tag] = ("gated", mode, ratio)
    paths["dev"] = ("selected", "memory", 1.0)
    return paths


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    settings = {"paths_fn": routes, "cls": State, "execute": forward}
    result = a.run(seed, k, kind, interrupt, coef, flips, models, **(settings | kw))
    gates = []
    forward(
        result["_pending"][0],
        models["adjust"],
        torch.from_numpy(models["gated"]),
        "memory",
        1.0,
        gates=gates,
    )
    result["gains"] = [v.item() for v in gates]
    return result


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
