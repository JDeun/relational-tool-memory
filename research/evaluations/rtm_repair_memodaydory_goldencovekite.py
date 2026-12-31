"""Delay projection until cause-dependent mode transport has altered the wiring marginal."""

import json

import numpy as np
import rtm_repair_memodaydory_fircliffhawk as small
import torch
from rtm_repair_memodaydory_glassbayibis import (
    GROUP,
    MASS,
    SIDES,
    a,
    answers,
    conditional,
    groups,
    intervene,
    keep,
    like,
    read,
)

SEEDS = range(338901001, 338901009)
PATHS = small.PATHS.copy()
PATHS["learn"] = PATHS["memory"]
PATHS.update(
    memory=("adjust", "factor_late", 0.0),
    lag=("adjust", "factor_early", 0.0),
    late_half=("adjust", "factor_mix", 0.0),
)
train = small.train

RATES = {"early": 0.0, "late": 1.0, "mix": 0.5}


class State(small.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        super().__init__(p, ar, core, w, mode, ratio)
        self.later = self.key in RATES or self.key.startswith("joint_")
        if self.later:
            self.h = np.repeat(self.h[:, None, :, :], 2, axis=1)

    def rates(self, info, x, y):
        return 1.0, RATES[self.key]

    def see(self, row, mask, pack):
        if not self.later:
            return super().see(row, mask, pack)
        old = self.p.sum((1, 2, 3))
        L = like(row, mask).transpose(0, 2, 1)
        w = self.h * L[:, :, None, :]
        mass = self.p * w.sum(-1)
        self.evidence = mass.sum()
        assert self.evidence > 0
        posterior = mass / self.evidence
        x = posterior.sum(-1)
        q = (self.p.sum(0)[..., None] * w).sum(2) / self.evidence
        now = x.sum((1, 2))
        self.belief = groups(now)
        ans = read(q.transpose(0, 2, 1), mask, pack)
        info = np.array([1.0, 2 * self.evidence - 1, now @ now, abs(now - old).sum()])
        write, carry = self.rates(info, x, conditional(q))
        self.gain = float(write if self.forced is None else self.forced)
        self.forced = None
        fade = self.fade * keep("adjust", self.core, old, now, self.evidence)
        components = (1 - fade) * posterior + fade * MASS[
            :, None, None, None
        ] * posterior.sum(0)
        y = conditional(w)
        y = 0.9 * y + 0.05 * (y[..., GROUP[1]] + y[..., GROUP[2]])
        self.history.append(2 * int(row[6]) - 1)
        flip = np.array(
            [[0.42 - 0.5 * self.scale * s, 0.42 + 0.5 * self.scale * s] for s in SIDES]
            + [
                [0.42 - 0.5 * self.lag * i * self.history[-1 - j]] * 2
                for i in (1, -1)
                for j in range(3)
            ]
        )
        t = np.where(
            np.eye(2, dtype=bool), 1 - flip[..., None, None], flip[..., None, None]
        )
        # Sum over origins before multiplying by the wiring vector.
        u = components.sum(-1)[:, :, None, :] * t
        moments = np.einsum("ircm,irms->rcms", t, components)
        late = conditional(np.einsum("rcms,rmsg->rcmg", moments, y))
        early = conditional(np.einsum("rms,rmsg->rmg", components.sum(0), y))
        self.h = carry * late + (1.0 - carry) * early[:, None]
        self.p = intervene(u, self.gain)
        assert (
            self.h.size + self.p.size == 152 and abs(self.h.sum(-1) - 1).max() < 1e-10
        )
        assert (
            self.p.min() >= 0
            and abs(self.p.sum() - 1) < 1e-10
            and abs(ans.sum() - 1) < 1e-10
        )
        return ans


def fixed_rates(w, mode, info, x, y):
    return 1.0, RATES[mode]


def normalize(x):
    z = x.sum(-1, keepdim=True)
    return torch.where(z > 0, x / z.clamp_min(1e-100), 0.1)


def forward(
    data,
    core,
    w,
    mode,
    ratio,
    trace=None,
    losses=None,
    examples=None,
    gates=None,
    pattern=None,
    rates=fixed_rates,
):
    key = mode.removeprefix("factor_")
    if not mode.startswith("factor_") or not (key in RATES or key.startswith("joint_")):
        return small.forward(
            data, core, w, mode, ratio, trace, losses, examples, gates, pattern
        )
    p, e, _, obs, masks, tabs, _, _, _ = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    out = []
    for t in range(20):
        before = state.sum((2, 3, 4))
        mass = state * obs[:, t, None]
        z = mass.sum((1, 2, 3, 4))
        post = mass / z[:, None, None, None, None]
        q = post.sum(1)
        ans = answers(q, masks[:, t], tabs[:, t])
        out.append(ans)
        x = post.sum(3)
        now = x.sum((2, 3))
        info = torch.stack(
            (
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - before).abs().sum(1),
            ),
            1,
        )
        alpha, beta = rates(w, key, info, x, normalize(q.transpose(-1, -2)))
        if losses is not None:
            losses.append(-z.log().mean())
        if gates is not None:
            gates.append(alpha)
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        prior_joint = (1 - forget) * post + forget * prior * post.sum(1, keepdim=True)
        moved = 0.9 * prior_joint + 0.05 * (
            prior_joint[:, :, :, GROUP[1]] + prior_joint[:, :, :, GROUP[2]]
        )
        history = e[:, t + 2 : t + 5, 40].flip(-1)
        r = scale * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        l = lag * torch.cat([history, -history], 1)
        flip = 0.42 - 0.5 * torch.cat(
            [r.expand(len(p), 3, 2), l[..., None].expand(-1, -1, 2)], 1
        )
        # Dense independent reference. Preserve both the old and the new mode.
        f = flip[..., None]
        joint = torch.stack(
            (
                moved[..., 0] * (1 - f),
                moved[..., 1] * f,
                moved[..., 0] * f,
                moved[..., 1] * (1 - f),
            ),
            -2,
        ).reshape(len(p), 9, 2, 2, 2, 10)
        u = joint.sum(-1)
        late = normalize(joint.sum(1))
        early = normalize(moved.sum(1).transpose(-1, -2))
        if torch.is_tensor(beta):
            beta = beta[:, None, None, None, None]
        h = beta * late + (1 - beta) * early[:, :, None]
        frac = u.sum(1)
        c = (
            u.sum(-1, keepdim=True)
            * (frac / frac.sum(-1, keepdim=True).clamp_min(1e-100))[:, None]
        )
        if torch.is_tensor(alpha):
            alpha = alpha[:, None, None, None, None]
        update = alpha * u + (1 - alpha) * c
        state = torch.einsum("bircm,brcmg->birgc", update, h)
        if trace is not None:
            trace.append((update[0].numpy(), h[0].numpy(), ans[0].numpy()))
    return torch.stack(out, 1)


def run(*args, **kw):
    kw.setdefault("cls", State)
    kw.setdefault("execute", forward)
    kw.setdefault("paths_fn", lambda: PATHS)
    return small.run(*args, **kw)


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
