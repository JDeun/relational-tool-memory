"""Vary the sign used for reading independently of both state updates."""

import json

import numpy as np
import rtm_repair_memodaydory_hazelpineauk as a
import torch
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES, cell

SEEDS = range(322501001, 322501009)


def split(mode):
    return (mode[5:], -1) if mode.startswith("flip_") else (mode, 1)


class State(a.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        mode, self.gain = split(mode)
        super().__init__(p, ar, core, w, mode, ratio)

    def read(self, features):
        y, h, logits = super().read(features)
        if self.gain != 1:
            y, _ = cell(features, self.h, self.w, "reverse")
        return y, h, logits


def forward(data, core, w, mode, ratio, trace=None, losses=None):
    mode, read_gain = split(mode)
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
        view = (raw + (1 + h) * (relation @ w[48:72].view(6, 4))).tanh()
        tilt = (view @ w[72:76]).exp()
        if losses is not None:
            losses.append(-z.log().mean())
        factor = tilt / (tilt * now).sum(1, keepdim=True)
        ans = ((now * factor)[:, :, None] * cond).sum(1)
        if read_gain != 1:
            view_read = (
                raw + read_gain * (1 + h) * (relation @ w[48:72].view(6, 4))
            ).tanh()
            weights = now * (view_read @ w[72:76]).exp()
            ans = (weights[:, :, None] * cond).sum(1) / weights.sum(1, keepdim=True)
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
        alpha = (info @ w[76:]).sigmoid()[:, None]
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


def routes():
    paths = a.routes()
    for tag in ("memory", "disable", "nofeed", "neither", "half", "contrary"):
        _, mode, ratio = paths[tag]
        paths[tag] = ("plus", "flip_" + mode, ratio)
    paths["stateflip"] = ("minus", "flip_memory", 1.0)
    paths["dev"] = ("selected", "memory", 1.0)
    return paths


def train(first, coef, n=8):
    return a.train(first, coef, n)


def run(seed, k, kind, interrupt, coef, flips, models, **kw):
    settings = {"paths_fn": routes, "cls": State, "execute": forward}
    z = a.run(seed, k, kind, interrupt, coef, flips, models, **(settings | kw))
    _, v, tags = z["_pending"]
    for one, two in (("memory", "minus"), ("plus", "stateflip")):
        assert np.max(abs(v[tags.index(one), 0] - v[tags.index(two), 0])) < 1e-10
    return z


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
